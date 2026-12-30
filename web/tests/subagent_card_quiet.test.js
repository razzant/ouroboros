// The open Available-subagents card (docs/DESIGN.md §6): current facts stay on the
// card, history and provenance wait in Details & history, and a Reviewer or row switch
// patches the card in place. Real geometry, focus and disclosures: the browser test
// tests/test_subagent_card_quiet_browser.py.
import assert from 'node:assert/strict';
import test from 'node:test';

import { ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL, profileOptionsFor } from '../modules/route_editor_primitives.js';
import { availableSubagentRowMarkup, createAvailableSubagentsEditor } from '../modules/subagents_settings.js';
import { lastReviewRunText, rowStatus, rowStatusReason, rowTaskRun, sessionRouteVerdict } from '../modules/subagent_status_primitives.js';
import { RUSSIAN, overlaid, speak } from './helpers/overlay_page.js';

const QUIET = { catalogKnown: false, accountsKnown: false, quotaKnown: false, statusError: '', snapshot: null };
const api = (extra = {}) => ({ subagent_id: 'scout', recommended_use: 'Research.',
    route: { kind: ROUTE_KIND_API_MODEL, target_id: 'openai::gpt-x' }, ...extra });
const session = (extra = {}) => ({ subagent_id: 'builder', recommended_use: 'Build.', access: 'full',
    route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-test' }, ...extra });

// Every element the painter may patch, created on first query when the row's markup carries it.
function fakeEditorDom() {
    let rebuilds = 0;
    let rows = [];
    const node = () => ({ textContent: '', hidden: false, dataset: {}, listeners: {},
        setAttribute() {}, toggleAttribute() {}, addEventListener(type, fn) { this.listeners[type] = fn; },
        dd: { textContent: '' }, querySelector() { return this.dd; } });
    const scope = (html) => {
        const nodes = new Map();
        return (selector) => {
            const key = selector.match(/^\[(data-[a-z-]+)(?:="([^"]+)")?\]/);
            if (!key || !html.includes(key[2] ? `${key[1]}="${key[2]}"` : key[1])) return null;
            if (!nodes.has(selector)) nodes.set(selector, node());
            return nodes.get(selector);
        };
    };
    const toolbar = scope('data-subagents-enabled data-subagents-intent data-review-pool-stays data-review-pool-count');
    const container = {
        scrollTop: 0,
        set innerHTML(html) {
            rebuilds += 1;
            rows = [...html.matchAll(/<article[^>]*data-subagent-row="([^"]+)"[^>]*>([\s\S]*?)<\/article>/g)]
                .map(([, key, body]) => {
                    const find = scope(body);
                    return { dataset: { subagentRow: key }, toggleAttribute() {}, querySelector: find,
                        querySelectorAll: () => [] };
                });
        },
        querySelector(selector) {
            const row = selector.match(/^\[data-subagent-row="([^"]+)"\]$/)?.[1];
            return row ? rows.find((item) => item.dataset.subagentRow === row) || null : toolbar(selector);
        },
        querySelectorAll: (selector) => (selector === '[data-subagent-row]' ? rows : []),
    };
    return { doc: { getElementById: () => container }, rows: () => rows, toolbar, rebuilds: () => rebuilds };
}

test('a Reviewer mark and a row switch patch the card in place, never rebuilding it', () => {
    const dom = fakeEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    editor.load({ enabled: true, items: [api({ subagent_id: 'one' }), api({ subagent_id: 'two' }), session()] });
    assert.equal(dom.rebuilds(), 1);
    const [one, two] = dom.rows();
    const intent = dom.toolbar('[data-subagents-intent]');
    assert.equal(intent.textContent, 'Saved');
    assert.equal(one.querySelector('[data-subagent-delivery-field]').hidden, true, 'an unmarked API row keeps its delivery hidden');

    one.querySelector('[data-subagent-field="review_eligible"]').listeners.change({ target: { checked: true } });
    assert.equal(dom.rebuilds(), 1, 'the box under the pointer is never replaced');
    assert.equal(one.querySelector('[data-subagent-delivery-field]').hidden, false);
    assert.equal(one.querySelector('[data-subagent-field="effort"] option[value=""]').textContent, 'Auto (reviews at the top of the chat range)');
    assert.equal(intent.textContent, 'Unsaved changes');
    // The twin of a marked row hears it in place too: one engine marked twice is a repeat.
    two.querySelector('[data-subagent-field="review_eligible"]').listeners.change({ target: { checked: true } });
    assert.deepEqual([two.querySelector('[data-subagent-review-notes]').textContent, dom.rebuilds()],
        ['Repeat of Subagent 1: another independent run of the same model, not a different reviewer.', 1]);
    one.querySelector('[data-subagent-field="enabled"]').listeners.change({ target: { checked: false } });
    assert.equal(one.querySelector('[data-subagent-review-exception]').textContent, 'Switched off, so not in the review pool.');
    one.querySelector('[data-subagent-field="review_eligible"]').listeners.change({ target: { checked: false } });
    assert.deepEqual([one.querySelector('[data-subagent-delivery-field]').hidden,
        one.querySelector('[data-subagent-review-exception]').hidden, dom.rebuilds()], [true, true, 1]);
    assert.equal(one.querySelector('[data-subagent-field="effort"] option[value=""]').textContent, 'Auto (work’s effort)');
    assert.equal(editor.setting.items[0].enabled, false);
    assert.equal('review_eligible' in editor.setting.items[0], false);
    editor.destroy();
});

test('the head holds identity, one availability word and a fixed Reviewer/actions slot', () => {
    const html = availableSubagentRowMarkup(session({ review_eligible: true, minted_from: 'review_lane' }), QUIET, 0);
    const head = html.slice(html.indexOf('class="available-subagent-head"'), html.indexOf('data-subagent-status-reason'));
    const slot = head.slice(head.indexOf('class="available-subagent-actions"'));
    assert.match(slot, /^class="available-subagent-actions">\s*<label class="available-subagent-reviewer">/);
    assert.deepEqual([...slot.matchAll(/data-subagent-(duplicate|remove)/g)].map((m) => m[1]), ['duplicate', 'remove']);
    assert.doesNotMatch(head, /review-facts|minted|Saved|Draft|In the review pool|session seat/);
    assert.match(head, /data-subagent-status data-tone="neutral" title="Agent session · live availability not checked">Not checked</);
});

test('setup names an edited draft itself: the intent word turns to Unsaved changes and back on a load', () => {
    const dom = fakeEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null, baseline: 'generated' });
    const setting = { enabled: true, items: [session()] };
    editor.load(setting);
    const intent = dom.toolbar('[data-subagents-intent]');
    assert.equal(intent.textContent, 'Generated draft');
    dom.rows()[0].querySelector('[data-subagent-field="review_eligible"]')
        .listeners.change({ target: { checked: true } });
    assert.equal(editor.dirty, true);
    assert.equal(intent.textContent, 'Unsaved changes');
    editor.load(setting);
    assert.equal(intent.textContent, 'Generated draft');
    editor.destroy();
});

test('the intent word is the read\'s fact: Automatic, Generated draft, Saved, and none before a load', () => {
    const dom = fakeEditorDom();
    const editor = createAvailableSubagentsEditor({ doc: dom.doc, win: null });
    const intent = () => dom.toolbar('[data-subagents-intent]').textContent;
    editor.paint();
    assert.equal(intent(), '', 'still loading: no word');
    const factory = { enabled: true, items: [api({ review_eligible: true, minted_from: 'factory_default' })] };
    for (const [options, word] of [
        [{ source: 'configured', automatic: true }, 'Automatic'], // the read's own catalog, following Main
        [{ source: 'undecided', automatic: true }, 'Generated draft'], // a candidate nothing runs yet
        [{ source: 'configured' }, 'Saved'], // saved, even row for row the factory's: actual intent, never rows
    ]) {
        editor.load(factory, options);
        assert.equal(intent(), word);
    }
    editor.load('{malformed', { source: 'invalid' });
    assert.equal(intent(), '', 'an unreadable catalog claims no intent');
    editor.destroy();
});

test('fields are labelled Source and wide Model, then Account, Effort and Access; Description, meta, Processing, Details follow', () => {
    const row = session({ route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: 'codex=gpt-test', credential_profile_id: 'lagoon' } });
    assert.doesNotMatch(availableSubagentRowMarkup(row, QUIET, 0), /data-processing-details/, 'a draft with no payer read cannot offer Processing');
    const html = availableSubagentRowMarkup(row, { ...QUIET, fastRead: { statuses: {} } }, 0);
    const grid = html.slice(html.indexOf('class="available-subagent-route"'), html.indexOf('available-subagent-purpose'));
    const labels = [...grid.matchAll(/class="ui-field available-subagent-field[^"]*">(\w[\w ]*?) </g)].map((m) => m[1]);
    assert.deepEqual(labels, ['Source', 'Model', 'Account', 'Reasoning effort', 'Access']);
    assert.match(grid, /available-subagent-field-model">Model /);
    assert.match(grid, /<option value="full" selected>Full system access<\/option><option value="workspace_write">Workspace write<\/option>/);
    assert.match(grid, />lagoon \(not checked\)</, 'the labelled field names the account alone and keeps the saved pin');
    const order = ['available-subagent-route', 'available-subagent-purpose', 'data-subagent-meta', 'data-processing-details', 'data-subagent-details']
        .map((marker) => html.indexOf(marker));
    assert.ok(order.every((index) => index >= 0));
    assert.deepEqual(order, [...order].sort((a, b) => a - b));
    assert.equal(profileOptionsFor([], '', { labelled: false })[0].label, 'Account: automatic rotation', 'unlabelled consumers keep the prefix');
    assert.equal(profileOptionsFor([], '', { labelled: true })[0].label, 'Automatic rotation');
});

test('Details & history keeps review cost, both histories, the stored spelling, origin and access help', () => {
    const state = { ...QUIET, apiModels: [], reviewPool: { pool: [{ subagent_id: 'scout', last_execution: {
        effective: { route: 'api_model', model: 'gpt-x' }, review_record_id: 'rev_9' } }] } };
    const html = availableSubagentRowMarkup(api({ review_eligible: true, minted_from: 'factory_default' }), state, 0);
    const details = html.slice(html.indexOf('data-subagent-details'));
    assert.match(details, /<summary>Details &amp; history<\/summary>/);
    assert.match(details, /<div hidden><dt>Review cost<\/dt><dd data-subagent-review-facts><\/dd><\/div>/, 'unsaved: no cost is promised');
    const measured = new Map([[JSON.stringify(['scout', ROUTE_KIND_API_MODEL, 'openai::gpt-x', 'standard', '']),
        { usd_per_review: 0.5, basis: 'observed_reviews', reviews: 1, low: 0.5, high: 0.5 }]]);
    assert.match(availableSubagentRowMarkup(api({ review_eligible: true, processing_preference: 'standard' }), { ...state, reviewCosts: measured }, 0),
        /<div><dt>Review cost<\/dt><dd data-subagent-review-facts>≈\$0\.50 per review \(1 measured\)<\/dd><\/div>/);
    assert.doesNotMatch(availableSubagentRowMarkup(api({ review_eligible: true, processing_preference: 'fast' }), { ...state, reviewCosts: measured }, 0), /\$0\.50 per review/);
    assert.match(details, /<div data-subagent-last-review><dt>Last review<\/dt><dd data-i18n-authored>API model · gpt-x · record rev_9<\/dd>/);
    assert.match(details, /<div hidden data-subagent-last-task><dt>Last task run<\/dt>/, 'no receipt, nothing claimed');
    assert.match(details, /<dt>Stored as<\/dt><dd data-i18n-authored>openai::gpt-x<\/dd>/);
    assert.match(details, /<dt>Origin<\/dt><dd>Factory reviewer<\/dd>/);
    assert.doesNotMatch(html.slice(0, html.indexOf('data-subagent-details')), /rev_9|openai::gpt-x<|Factory reviewer/);
    const sessionHtml = availableSubagentRowMarkup(session(), QUIET, 0);
    assert.match(sessionHtml, /<dd id="actor-builder-access-help">Full system access \(the default\) can reach outside the working folder/);
});

test('the engine\'s own reason waits in Details, as written', () => {
    const said = 'every enabled account has reached its saved quota reserve (<88%>)';
    const held = (reason) => ({ ...QUIET, catalogKnown: true, accountsKnown: true, quotaKnown: true, snapshot: {
        harnesses: [{ id: 'codex', status: 'ok', enabled: true, models: [{ id: 'gpt-test' }] }], quota: [],
        profiles: { profiles: [{ profile: { harness_id: 'codex', profile_id: 'work', enabled: true }, status: { verification: 'passed' } }],
            accountPools: [{ harness_id: 'codex', next_up: { kind: 'none', reason } }] } } });
    const html = availableSubagentRowMarkup(session(), held(said), 0);
    const [card, details] = [html.slice(0, html.indexOf('data-subagent-details')), html.slice(html.indexOf('data-subagent-details'))];
    assert.match(card, /accounts are signed in, but none is offered now · see Details &amp; history/);
    assert.doesNotMatch(card, /quota reserve/, 'the card says the state; its cause is a detail');
    assert.match(details, /<div data-subagent-engine-reason><dt>Engine’s reason<\/dt><dd data-i18n-authored>every enabled account has reached its saved quota reserve \(&lt;88%&gt;\)<\/dd>/);
    assert.match(availableSubagentRowMarkup(session(), QUIET, 0), /<div hidden data-subagent-engine-reason>/, 'nothing to quote, nothing shown');
    const { asked } = overlaid(() => availableSubagentRowMarkup(session(), held('a quill is busy'), 0));
    assert.ok(asked.includes('{agent} · accounts are signed in, but none is offered now · see Details & history'));
    assert.deepEqual(asked.filter((key) => /quill/.test(key)), [], 'its words stay its own in every language');
});

test('a status reason line says only what the head word does not', () => {
    const gone = { catalogKnown: true, accountsKnown: true, quotaKnown: true, snapshot: { harnesses: [] } };
    assert.equal(rowStatusReason(rowStatus(session(), gone)), '', 'a bare "currently unavailable" repeats the word');
    const missingModel = { ...gone, snapshot: { harnesses: [{ id: 'codex', status: 'ok', models: [{ id: 'other' }] }] } };
    assert.equal(rowStatusReason(rowStatus(session(), missingModel)), 'codex · selected model gpt-test currently unavailable');
    assert.equal(sessionRouteVerdict(session(), missingModel).reason, 'codex · selected model gpt-test currently unavailable');
});

test('the toolbar names Delegation and one intent word; edit-toggled pool lines sit below the rows', () => {
    const dom = fakeEditorDom();
    let html = '';
    const container = dom.doc.getElementById();
    const doc = { getElementById: () => new Proxy(container, { set(target, key, value) {
        if (key === 'innerHTML') html = value;
        target[key] = value; return true;
    } }) };
    const editor = createAvailableSubagentsEditor({ doc, win: null, baseline: 'generated' });
    editor.load({ enabled: false, items: [api({ review_eligible: true })] }, { source: 'onboarding_default' });
    assert.match(html, /aria-label="Delegation to these subagents"[^>]*>\s*Delegation\s*<\/label>/);
    assert.match(html, /data-subagents-intent data-tone="neutral" title="Generated draft">Generated draft</);
    assert.match(html, /data-review-pool-stays >Delegation is off; rows marked Reviewer still review\.</);
    const list = html.indexOf('class="available-subagents-list"');
    assert.ok(html.indexOf('data-review-pool-empty') > list && html.indexOf('data-subagents-validation') > list,
        'a line a row edit toggles never sits above the rows it would push');
    assert.ok(html.indexOf('data-review-pool-note') < list, 'read failures stay at the top');
    editor.destroy();
});

test('a pinned account, a model and a computer in an agent\'s status are never asked of the translator; the sentence is', (t) => {
    const row = (target, pin = '') => ({ ...session(), route: { kind: ROUTE_KIND_AGENT_SESSION, target_id: target, ...(pin ? { credential_profile_id: pin } : {}) } });
    const state = { catalogKnown: true, accountsKnown: true, quotaKnown: true, snapshot: { harnesses: [{ id: 'codex', status: 'ok', models: [{ id: 'other' }], models_error: 'busy' }] } };
    const away = { ...state, computers: { new_sessions: 'q', agents: {}, engines: [{ name: 'q', label: 'Quill box', trusted: true, enabled: true }] } };
    const { page, asked } = overlaid(() => [rowStatus(row('codex=quill-1', 'quill@private.test'), state), rowStatus(row('codex=quill-1'), { ...state, snapshot: { harnesses: [{ id: 'codex', status: 'ok', models: [{ id: 'other' }] }] } }),
        rowStatus(row('codex=quill-1'), away), rowStatus(api(), QUIET)].map(({ label, text }) => `<span title="${text}">${label}</span>`).join(''));
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    assert.match(page.querySelector('span').getAttribute('title'), /^codex · pinned account quill@private\.test currently unavailable/);
    for (const key of ['{agent} · pinned account {account} currently unavailable', '{agent} · selected model {model} currently unavailable', '{provider} API model · availability is checked when a child starts',
        'Starts on {computer} · its accounts there are checked when a session starts; a request in chat may place it elsewhere', 'Unavailable']) assert.ok(asked.includes(key), `${key} is asked for`);
    // A record of Details is shown as written, so its own words are said before it is drawn.
    t.after(() => speak());
    speak({ ...RUSSIAN, entries: { 'Settings not reported': { text: 'Настройки неизвестны' }, 'record {id}': { text: 'запись {id}' } } });
    const receipt = { selected_subagent_id: 'builder', requested_model: 'quill-1', applied_model: 'quill-1', route: 'codex' };
    assert.match(rowTaskRun(session(), { snapshot: { subagent_last_delegation: receipt } }), /^Настройки неизвестны · codex session · quill-1/);
    assert.match(lastReviewRunText({ effective: { model: 'quill-1' }, record_id: 'rev_quill' }), / · запись rev_quill$/);
});
