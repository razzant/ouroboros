// Settings › Accounts and keys › Claude Code: the Claude Code model source (Claudexor #859). One row saves the owner's
// choice; the line under it says what the engine offers now, read apart from the choice, so a saved On the running
// engine does not have yet says so, says what that Restart cuts off, and a Restart is read again. The fake server
// answers as the server does (gateway/settings.py and gateway/models.py).
import assert from 'node:assert/strict';
import test from 'node:test';

import { CLAUDE_SOURCE_KEY, SOURCES_QUERY, claudeMainStep, claudeSourceLine, mainUsesClaude, mountClaudeModelSource, sourceOffered } from '../modules/claude_model_source.js';
import { createClaudexorStatusStore } from '../modules/claudexor_status_store.js';
import { createModelCatalogStore } from '../modules/model_catalog_store.js';
import { MODEL_CATALOG_TIMEOUT_MS, watchEngineModelCatalog } from '../modules/settings_catalog.js';
import { CONFIRMS, forgetSettingRows, outcomeLine, readSettings, settingsSnapshot } from '../modules/settings_controls.js';
import { rowById } from '../modules/settings_rows.js';
import { setup } from './dashboard_dom_fixture.js';

const response = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
const settle = async (rounds = 10) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const OFFERED = { model_sources: [{ id: 'codex' }, { id: 'claude', label: 'Claude', credentialHarness: 'claude', processingPreferences: [] }], errors: [] };
const WITHOUT = { model_sources: [{ id: 'codex' }], errors: [] };
const FAILED = { model_sources: [], errors: [{ provider_id: 'claudexor', error: 'engine unreachable' }] };
const requests = (active, queued) => ({ active: { model: active, non_model: 0 }, queued: { model: queued, non_model: 0 } });
const running = (extra = {}) => ({ state: 'running', self_started: true, engine_build_sha: 'b'.repeat(40),
    admission: requests(0, 0), ...extra });
const NAMED = /offers Claude Code.*Models.*Main.*Claude \(model\)/i;
const UNREAD_STATUS = /Claudexor.*status.*Claude Code availability.*unknown/i;
const UNREAD_SOURCES = /could not read.*model sources/i;
const READING = /reading.*model sources/i;
const RESTART = /restart.*Claudexor.*apply/i;
const REQUEST_RISK = /stop.*active and queued model requests/i;
const LAUNCH = /from the launch environment.*saved here/i;
const SAVED_WAIT = /saved.*next starts Claudexor/i;
// Where Restart Claudexor stands for a reader of the card, and for one of the Main model in Models.
const PLACE = '(above|in Settings › Accounts and keys › Claude Code)';
// A recovery as the switch's card says it under the status line, and as the step in Models says it, which has none.
const RECOVERY = new RegExp('^(What Claudexor offers is read here once it is ready\\.|'
    + 'Claude Code is turned on\\. Claudexor is still recovering after its start\\. What it offers is read here once it is ready\\.)$');

test('the row is one switch on the Claude Code page, asked before it turns on, saying when it applies', async () => {
    const row = rowById(CLAUDE_SOURCE_KEY);
    assert.equal(row.page, 'accounts/claude');
    assert.equal(row.control.kind, 'switch');
    assert.equal(row.codec, 'bool');
    for (const fact of [/own use.*this computer/i, /Anthropic.*terms.*your account/i, /no confirmation/i]) assert.match(row.meta, fact);
    assert.doesNotMatch(row.meta, /has not approved/, 'what Anthropic decided is not claimed');
    for (const fact of [/unmodified claude program/i, /same plan limits.*agents and reviews/i, /5 MiB/i, /newest 20/i,
        /PDF.*audio.*video.*left out/i, /Main.*Context window.*automatic sizing.*1M.*including the reply.*your account confirms.*\[1m\]/i,
        /no output limit is sent.*Max output tokens.*room.*reply/i, /stays in Low until it ends/i,
        /token private/i, /own claude\.ai account.*profile managed by this Claudexor/i,
        /terminal login.*API keys.*manually supplied OAuth.*won’t work/i]) assert.match(row.more, fact);
    assert.match(outcomeLine(row, { state: 'saved', effect: 'next_task_engine', old: false, token: 't' }).text, SAVED_WAIT);
    const asked = [];
    const ask = async (question) => { asked.push(question); return false; };
    assert.equal(await CONFIRMS[row.confirm](row, true, false, ask), false, 'a No keeps it off');
    assert.equal(asked.length, 1);
    // Every condition stands in the question before anything is saved.
    for (const condition of [
        /own use.*this computer.*Anthropic.*terms.*your account.*no confirmation/is,
        /shares.*plan limits.*Claude Code agents and reviews/is, /may retry.*more quota/is,
        /client.*Claudexor.*token.*tunnel/is, /chats and roles without a model.*Main.*Safety follows Light/is,
        /next starts Claudexor/i]) assert.match(asked[0].body, condition);
    assert.match(asked[0].confirmLabel, /turn on/i);
    for (const words of [row.more, asked[0].body]) {
        assert.match(words, /Usage credits.*Extra usage.*charge.*beyond.*plan/is);
        assert.match(words, /Ouroboros spending limits.*not cover/i);
        assert.match(words, /Settings.*Usage.*claude\.ai/i);
    }
    assert.doesNotMatch(asked[0].body, /each account on this page shows/, 'Ouroboros does not know whether Extra usage is on');
    assert.equal(await CONFIRMS[row.confirm](row, false, true, ask), true, 'turning it off asks nothing');
    assert.equal(await CONFIRMS[row.confirm](row, true, true, ask), true, 'already on asks nothing');
    assert.equal(asked.length, 1);
});

test('what the engine offers is read from its sources list, never guessed', () => {
    assert.deepEqual([OFFERED, WITHOUT, FAILED, null, {}].map(sourceOffered), [true, false, null, null, null]);
    assert.equal(sourceOffered({ ...WITHOUT, read_state: 'partial' }), null);
    assert.equal(sourceOffered({ ...OFFERED, read_state: 'stale' }), null);
    assert.equal(sourceOffered({ ...OFFERED, model_sources_complete: false }), null, 'retained rows are not a new read');
    assert.equal(sourceOffered({ ...WITHOUT, model_sources_complete: true, read_state: 'partial',
        errors: [{ provider_id: 'example-api', error: 'inventory unavailable' }] }), false, 'a different inventory failure does not obscure a completed engine read');
});

test('the line keeps the saved choice and the engine apart, in each state the facts allow', () => {
    const line = (desired, daemon, answer) => claudeSourceLine({ desired, daemon, answer });
    assert.equal(line(undefined, running(), OFFERED), null, 'the choice not read: the row says Reading…');
    assert.equal(line(true, running(), OFFERED).tone, 'ok');
    assert.match(line(true, running(), OFFERED).text, NAMED);
    assert.match(line(true, running(), { model_sources: [{ id: 'claude', label: '', credentialHarness: 'claude' }], errors: [] }).text,
        /Claude Code \(model\)/, 'named as the list would name it, never a fixed word');
    assert.equal(line(false, running(), WITHOUT), null, 'Off and not offered: the row alone');
    for (const [fact, state] of [[line(false, running(), OFFERED), /still offers Claude Code.*starts again/i],
        [line(true, running({ claude_model_source: { given: false } }), WITHOUT), /started without/i],
        [line(true, running({ claude_model_source: null }), WITHOUT), /does not offer/i]]) {
        assert.match(fact.text, state);
        assert.match(fact.text, RESTART);
    }
    assert.match(line(true, running({ claude_model_source: { given: false, refused: 'settings_unreadable' } }), WITHOUT).text,
        /started without Claude Code.*setting.*could not be read/i);
    assert.match(line(true, running({ claude_model_source: { given: true } }), WITHOUT).text,
        /started with Claude Code.*no Claude Code models.*check.*version/i, 'given and still absent');
    const unread = line(true, running(), FAILED);
    assert.deepEqual([unread.tone, unread.details], ['warn', 'engine unreachable']);
    assert.match(unread.text, UNREAD_SOURCES);
    assert.match(unread.text, /refresh/i);
    assert.match(line(true, { state: 'starting' }, { error: 'timeout' }).text, UNREAD_SOURCES);
    // While the sources are still being read nothing is claimed about them.
    assert.equal(line(true, running(), null), null);
    assert.equal(line(false, running(), null), null);
    // A running engine can still offer Claude Code to other clients, whatever Main's route.
    const reading = (desired) => claudeSourceLine({ desired, daemon: running(), reading: true });
    for (const value of [true, false]) {
        assert.equal(reading(value).tone, 'muted');
        assert.match(reading(value).text, READING);
    }
    assert.equal(claudeSourceLine({ desired: false, reading: true }), null, 'no engine status has landed yet');
    // A snapshot held past a failed status read is not the engine now: its facts are not repeated.
    const lost = (desired, mainUses = false) => claudeSourceLine({ desired, mainUses, daemon: running(), answer: OFFERED,
        statusError: 'HTTP 502' });
    for (const fact of [lost(true), lost(false, true), lost(false)]) {
        assert.deepEqual([fact.tone, fact.details], ['warn', 'HTTP 502']);
        assert.match(fact.text, UNREAD_STATUS);
    }
    assert.equal(claudeSourceLine({ desired: undefined, statusError: 'HTTP 502' }), null, 'the saved setting is unread');
    // Before Claudexor is set up the server answers an empty list without asking an engine: not "does not offer".
    const NOT_SET_UP = { items: [], errors: [], model_sources: [] };
    assert.match(line(true, { state: 'not_provisioned' }, NOT_SET_UP).text, /not started.*add.*Claude Code account/i);
    assert.equal(line(false, { state: 'not_provisioned' }, NOT_SET_UP), null);
    for (const answer of [null, NOT_SET_UP]) {
        const stale = line(true, { state: 'stale', last_error: 'daemon_unreachable: refused' }, answer);
        assert.match(stale.text, /not running.*start it with this choice.*Restart Claudexor/i, 'its empty list says nothing about what it offers');
        assert.equal(stale.details, 'daemon_unreachable: refused');
    }
    assert.equal(line(true, null, WITHOUT), null, 'the engine status not read yet: nothing guessed');
    assert.equal(line(true, null, OFFERED), null);
    assert.equal(line(false, {}, WITHOUT), null);
    const foreign = line(true, { state: 'running', ownership_problem: 'foreign' }, OFFERED);
    assert.equal(foreign.details, 'foreign');
    assert.match(foreign.text, /does not manage.*switch does not change.*offers Claude Code/i);
    const foreignUnknown = line(true, { state: 'running', ownership_problem: 'foreign' }, null).text;
    assert.match(foreignUnknown, /does not manage.*switch does not change/i);
    assert.doesNotMatch(foreignUnknown, /offers? Claude Code/i);
});

/** What the card says of a saved On, and what Models says beside the Main model, for the same engine facts. */
const bothPlaces = (daemon, { answer = null, ...rest } = {}) => {
    const card = claudeSourceLine({ desired: true, daemon, answer, ...rest });
    const step = claudeMainStep({ settings: { [CLAUDE_SOURCE_KEY]: true }, daemon, sources: answer, statusError: rest.statusError });
    if (step) assert.deepEqual([Object.keys(step), step.text.startsWith('Claude Code is turned on. ')], [['tone', 'text'], true]);
    return [card, step];
};

test('an owed Restart is told by the start fact before any list is read, on the card and beside Main in Models', () => {
    for (const [fact, why] of [[{ given: false }, 'was started without it'],
        [{ given: false, refused: 'settings_unreadable' }, 'started without Claude Code because this setting could not be read then']]) {
        for (const read of [{}, { reading: true }, { answer: FAILED }, { answer: { error: 'timeout' } }, { answer: WITHOUT }]) {
            for (const said of bothPlaces(running({ claude_model_source: fact }), read)) {
                assert.equal(said.tone, 'warn');
                assert.match(said.text, new RegExp(`${why}\\. Restart Claudexor ${PLACE} to apply it\\.$`));
            }
        }
    }
    const [card, step] = bothPlaces(running({ claude_model_source: { given: false } }));
    assert.match(card.text, /Restart Claudexor above/);
    assert.match(step.text, /Restart Claudexor in Settings › Accounts and keys › Claude Code/);
    // A start that took the choice, or one nobody saw, owes nothing until the engine's own list lacks the source.
    for (const claude_model_source of [{ given: true }, null]) {
        assert.deepEqual(bothPlaces(running({ claude_model_source })), [null, null]);
        for (const said of bothPlaces(running({ claude_model_source }), { answer: WITHOUT })) {
            assert.match(said.text, claude_model_source ? /lists no Claude Code models\. Check its version/ : /does not offer it yet\. Restart Claudexor/);
        }
    }
    // Models says nothing of a source that is offered, turned off, or not known to be turned on.
    const owed = { settings: { [CLAUDE_SOURCE_KEY]: 'true' }, daemon: running({ claude_model_source: { given: false } }) };
    assert.ok(claudeMainStep(owed));
    for (const quiet of [{ sources: OFFERED }, { settings: { [CLAUDE_SOURCE_KEY]: false } }, { settings: null }, { daemon: null }]) {
        assert.equal(claudeMainStep({ ...owed, ...quiet }), null);
    }
});

test('an engine that recovers, is silent, not running, not ours or not read is said as that, each with its own next step', () => {
    const recovering = (fact) => running({ servingMode: 'recovery_only', claude_model_source: fact });
    const silent = { state: 'stale', self_started: true, claude_model_source: { given: true }, last_error: 'no answer' };
    const stopped = new RegExp(`not running\\. To start it with this choice, use Restart Claudexor ${PLACE}\\.$`);
    for (const [daemon, tone, words, extra] of [
        [recovering({ given: true }), 'muted', RECOVERY],
        [recovering({ given: true }), 'muted', RECOVERY, { answer: FAILED }],
        [recovering({ given: false }), 'warn', new RegExp(`started without it\\. Restart Claudexor ${PLACE} to apply this choice; that can wait until it has recovered\\.$`)],
        [silent, 'muted', /is not answering\. Its model sources are read here once it does\.$/],
        [{ ...silent, claude_model_source: { given: false } }, 'muted', /is not answering\. Its model sources are read here once it does\.$/],  // no Restart advice yet
        // Another process of this installation started it: nothing says how, and a Restart would cut its live requests.
        [{ ...silent, self_started: false, silent: true, claude_model_source: null }, 'muted', /is not answering\. Its model sources are read here once it does\.$/],
        [{ state: 'stale', last_error: 'daemon_recovery_only: late' }, 'muted', stopped],  // the state decides, never its words
        [{ state: 'foreign_daemon' }, 'muted', stopped],
        [{ state: 'running', ownership_problem: 'other home' }, 'warn', /Ouroboros does not manage this Claudexor, so (this switch|that choice) does not change it\.$/],
        [{ state: 'not_provisioned' }, 'muted', new RegExp('starts with this choice when you add a Claude Code account (here|in Settings › Accounts and keys › Claude Code)\\.$')],
        [recovering({ given: false }), 'warn', UNREAD_STATUS, { statusError: 'HTTP 502' }],
    ]) {
        for (const said of bothPlaces(daemon, extra)) {
            assert.equal(said.tone, tone, said.text);
            assert.match(said.text, words);
        }
    }
    // A state that says nothing of the start claims nothing; a list that failed has its own line in Models.
    assert.deepEqual(bothPlaces({ state: 'unreachable' }), [null, null]);
    const [failed, step] = bothPlaces({ state: 'unreachable' }, { answer: FAILED });
    assert.match(failed.text, UNREAD_SOURCES);
    assert.equal(step, null);
    // Off: other clients can still use a recovering engine's source; the rest matters only where Main goes to it.
    const off = (daemon, mainUses = false) => claudeSourceLine({ desired: false, daemon, mainUses });
    assert.equal(off(recovering({ given: false })).text, 'What Claudexor offers is read here once it is ready.');
    // A choice from the launch environment is not called saved.
    assert.equal(claudeSourceLine({ desired: true, daemon: recovering({ given: true }), fromEnv: true }).text,
        'On from the launch environment until saved here. What Claudexor offers is read here once it is ready.');
    for (const daemon of [silent, { state: 'stale' }]) assert.equal(off(daemon), null);
    assert.match(off(silent, true).text, /not answering/);
    const stranded = off({ state: 'stale' }, true);
    assert.equal(stranded.tone, 'warn');
    assert.match(stranded.text, /not running.*Main.*uses Claude Code.*choose another source.*Models/i);
});

test('the line says which model requests Restart cuts off, and only a count of none is silent', () => {
    const pending = (admission) => claudeSourceLine({ desired: true, answer: WITHOUT,
        daemon: running({ claude_model_source: { given: false }, admission }) }).text;
    assert.match(pending(requests(0, 0)), RESTART);
    assert.doesNotMatch(pending(requests(0, 0)), REQUEST_RISK);
    for (const facts of [requests(1, 0), requests(0, 2), requests(3, null)]) {
        assert.match(pending(facts), REQUEST_RISK);
        assert.doesNotMatch(pending(facts), /unknown/i);
    }
    for (const facts of [null, undefined, requests(null, 0), requests(0, null)]) {
        assert.match(pending(facts), REQUEST_RISK);
        assert.match(pending(facts), /total.*unknown/i);
    }
    // No Restart to make, nothing about it.
    const ready = claudeSourceLine({ desired: true, answer: OFFERED, daemon: running({ admission: null }) }).text;
    assert.match(ready, NAMED);
    assert.doesNotMatch(ready, /restart/i);
});

test('a choice an operator variable makes says where it comes from, before the engine facts', () => {
    const seeded = (desired, daemon, answer) => claudeSourceLine({ desired, daemon, answer, fromEnv: true });
    const off = seeded(false, running(), WITHOUT);
    assert.equal(off.tone, 'muted');
    assert.match(off.text, /^Off\b/i);
    assert.match(off.text, LAUNCH);
    assert.doesNotMatch(off.text, /restart|Models/i);
    assert.ok(off.details.includes(CLAUDE_SOURCE_KEY), 'the variable in Details');
    const on = seeded(true, running(), OFFERED);
    assert.equal(on.tone, 'ok');
    assert.match(on.text, /^On\b/i);
    assert.match(on.text, LAUNCH);
    assert.match(on.text, NAMED);
    assert.ok(on.text.search(LAUNCH) < on.text.search(NAMED));
    assert.ok(on.details.includes(CLAUDE_SOURCE_KEY));
    assert.equal(seeded(undefined, running(), OFFERED), null, 'the choice not read: nothing said yet');
});

test('the line says when Main goes to Claude Code, and the next step when the engine drops it', () => {
    const line = (desired, daemon, answer) => claudeSourceLine({ desired, daemon, answer, mainUses: true });
    const ready = line(true, running(), OFFERED);
    assert.equal(ready.tone, 'ok');
    assert.match(ready.text, /offers Claude Code.*Main.*uses/i);
    const still = line(false, running(), OFFERED).text;
    assert.match(still, /still offers Claude Code.*starts again/i);
    assert.match(still, /Main.*uses Claude Code.*choose another source.*Models.*restart Claudexor/i, 'move before restart');
    assert.match(line(false, running({ admission: requests(2, 0) }), OFFERED).text, REQUEST_RISK);
    const unavailable = line(false, running(), WITHOUT);
    assert.equal(unavailable.tone, 'warn');
    assert.match(unavailable.text, /Main.*uses Claude Code.*does not offer.*choose another source.*Models/i);
    assert.match(line(true, { state: 'running', ownership_problem: 'foreign' }, WITHOUT).text,
        /does not offer Claude Code.*Main.*uses Claude Code.*choose another source.*Models/i);
    assert.match(line(false, running(), FAILED).text, UNREAD_SOURCES);
    const main = (model, local = false) => mainUsesClaude({ OUROBOROS_MODEL: model, USE_LOCAL_MAIN: local });
    assert.deepEqual([main('claudexor::claude=claude-opus-5-6[1m]'), main('claudexor::claude=sonnet', 'true'),
        main('claudexor::codex=gpt-test'), main('claude-opus-5'), mainUsesClaude(null)], [true, false, false, false, false]);
});

/** The settings document and the sources list as the server answers them; `engine` is the status store's facts. */
function page(t, { stored = false, absent = false, receiptStrings = false, launch, sources = WITHOUT,
    main = 'claudexor::codex=gpt-test', answer = () => true } = {}) {
    forgetSettingRows();
    const env = setup(t);
    const document = { ...(!absent && { [CLAUDE_SOURCE_KEY]: stored }), OUROBOROS_MODEL: main, USE_LOCAL_MAIN: false };
    const posts = [];
    let version = 0;
    let settingsReads = 0;
    const readback = { failure: '', change: (value) => { document[CLAUDE_SOURCE_KEY] = value; version += 1; } };
    const effective = () => document[CLAUDE_SOURCE_KEY] ?? launch ?? false;
    env.routes.set('/api/settings', (_url, init = {}) => {
        if (init.method !== 'POST') {
            settingsReads += 1;
            if (readback.failure === 'transport') return response({ error: 'unreachable' }, 503);
            return response({ ...document, [CLAUDE_SOURCE_KEY]: effective(), _meta: {
                effects: { [CLAUDE_SOURCE_KEY]: 'next_task_engine' }, tokens: { [CLAUDE_SOURCE_KEY]: `t${version}` },
                unreadable: readback.failure === 'document',
                from_environment: !readback.failure && launch !== undefined && document[CLAUDE_SOURCE_KEY] == null ? [CLAUDE_SOURCE_KEY] : [] } });
        }
        const body = JSON.parse(init.body);
        posts.push(body);
        const old = effective(), storedBefore = document[CLAUDE_SOURCE_KEY];
        if (body.unset?.includes(CLAUDE_SOURCE_KEY)) delete document[CLAUDE_SOURCE_KEY];
        else document[CLAUDE_SOURCE_KEY] = body[CLAUDE_SOURCE_KEY];
        if (storedBefore !== document[CLAUDE_SOURCE_KEY]) version += 1;
        return response({ status: 'saved', changes: old === effective() ? {} : { [CLAUDE_SOURCE_KEY]: {
            old: receiptStrings ? String(old) : old, new: effective(), old_absent: storedBefore === undefined,
            ...(storedBefore === null ? { undo_unset: true } : {}), token: `t${version}` } },
            next_task_changed: true, restart_state: { restart_required: false, restart_keys: [] } });
    });
    const answers = { current: sources };
    env.routes.set(SOURCES_QUERY, () => response(answers.current));
    const listeners = [];
    const store = { snapshot: { daemon: running({ claude_model_source: { given: effective() } }) },
        subscribe(listener) { listeners.push(listener); return () => listeners.splice(listeners.indexOf(listener), 1); } };
    const catalogReads = [];
    const opened = [];
    const asked = [];
    const section = env.document.createElement('section');
    env.mount.appendChild(section);
    const refresh = async () => { catalogReads.push(1); };
    t.after(watchEngineModelCatalog(store, { refresh, invalidate() {} }));
    const card = mountClaudeModelSource(section, { store, refreshCatalog: refresh,
        ctx: { ask: async (question) => { asked.push(question); return answer(); }, openSettings: (path) => opened.push(path) } });
    t.after(() => card.dispose());
    const toggle = async (on) => {
        const input = section.querySelector('[data-setting-control]');
        input.checked = on;
        await section.fire('change', { target: input });
        await settle();
    };
    const restart = async (fact, error = '') => {
        store.snapshot = { daemon: running({ claude_model_source: fact }) };
        store.error = error;
        listeners.forEach((listener) => listener(store));
        await settle();
    };
    const line = () => section.querySelector('[data-claude-source-line]');
    const undo = async () => {
        await section.fire('click', { target: section.querySelector('[data-setting-undo]') });
        await settle();
    };
    const input = () => section.querySelector('[data-setting-control]');
    return { env, section, posts, answers, store, catalogReads, opened, asked, toggle, restart, line, undo, input, readback,
        settingsReads: () => settingsReads, result: () => section.querySelector('[data-setting-result]').textContent };
}

test('a lost Off write and lost readback leave no restart advice from old On', async (t) => {
    const view = page(t);
    await settle();
    await view.toggle(true);
    assert.match(view.line().textContent, RESTART);
    const settings = view.env.routes.get('/api/settings');
    view.env.routes.set('/api/settings', (url, init = {}) => {
        const result = settings(url, init);
        if (init.method === 'POST') {
            view.readback.failure = 'transport';
            throw new TypeError('Failed to fetch after saving the choice');
        }
        return result;
    });
    await view.toggle(false);
    assert.equal(view.line().hidden, true);
    assert.equal(claudeMainStep({ settings: settingsSnapshot(), daemon: view.store.snapshot.daemon }), null, 'nor in Models');
    assert.equal(view.input().disabled, true);
    assert.equal(view.posts.length, 2);
    view.readback.failure = '';
    await readSettings();
    await settle();
    assert.equal(view.line().hidden, true);
    assert.equal(view.input().checked, false);
    assert.equal(view.input().disabled, false);
    assert.equal(view.posts.length, 2, 'an unknown write is never replayed');
});

test('turning it on asks, saves, says it waits for a restart; the restart is read again and the catalog follows', async (t) => {
    const view = page(t);
    await settle();
    assert.equal(view.line().hidden, true, 'off and not offered: nothing beyond the row');
    await view.toggle(true);
    assert.equal(view.asked.length, 1, 'turning it on is asked first');
    assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: true }]);
    assert.match(view.result(), SAVED_WAIT);
    assert.equal(view.line().hidden, false);
    assert.match(view.line().textContent, RESTART);
    // Restart Claudexor (or a quit and reopen) starts a new child with the choice: its sources are read again.
    view.answers.current = OFFERED;
    await view.restart({ given: true });
    assert.match(view.line().textContent, NAMED);
    assert.equal(view.catalogReads.length, 1, 'the pickers read the model catalog again once');
    assert.equal(view.result(), 'Saved · Undo', 'the start took the choice: the wait goes, the result and Undo stay');
    // An identical status poll reads nothing new and keeps the words.
    await view.restart({ given: true });
    assert.equal(view.catalogReads.length, 1);
    // Off is never asked; the running engine keeps offering it until it starts again.
    await view.toggle(false);
    assert.equal(view.asked.length, 1);
    assert.deepEqual(view.posts.at(-1), { [CLAUDE_SOURCE_KEY]: false });
    assert.match(view.line().textContent, /still offers Claude Code.*starts again/i);
    assert.match(view.result(), /applies when Ouroboros next starts Claudexor/, 'it waits again');
    view.answers.current = WITHOUT;
    await view.restart({ given: false });
    assert.equal(view.result(), 'Saved · Undo', 'and stops saying so once that start took Off');
    assert.equal(view.line().hidden, true);
    // Models is one press away; the service roles that follow Main are said once.
    assert.match(view.section.querySelector('[data-claude-source-roles]').textContent,
        /chats and roles without a model.*Claude Code.*Main.*Light.*Vision.*consciousness.*Safety follows Light/i);
    await view.section.fire('click', { target: view.section.querySelector('[data-claude-source-models]') });
    assert.deepEqual(view.opened, ['models']);
});

test('a saved Main on Claude Code is said while the switch is Off and the engine does not offer it', async (t) => {
    const view = page(t, { main: 'claudexor::claude=claude-opus-5-6[1m]' });
    await settle();
    assert.match(view.line().textContent, /Main.*uses Claude Code.*does not offer/i);
    assert.deepEqual(view.posts, [], 'saying it changes nothing');
});

test('a sources read that fails says so with its words; nothing is guessed from the saved choice', async (t) => {
    const view = page(t, { stored: true, sources: FAILED });
    await settle();
    assert.equal(view.line().hidden, false);
    assert.match(view.line().textContent, /Could not read which model sources Claudexor offers\./);
});

test('returning to the page reads the sources again, and the catalog follows a change', async (t) => {
    const view = page(t, { stored: true, sources: FAILED });
    await settle();
    assert.match(view.line().textContent, /Could not read/);
    view.answers.current = OFFERED;
    const shown = async (path) => {
        view.env.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path } });
        await settle();
    };
    await shown('models');
    assert.match(view.line().textContent, /Could not read/, 'another page reads nothing here');
    await shown('accounts/claude');
    assert.match(view.line().textContent, /Claudexor offers Claude Code models now/);
    assert.equal(view.catalogReads.length, 1);
    await shown('accounts/claude');
    assert.equal(view.catalogReads.length, 1, 'the same answer reads no catalog');
});

test('a choice moved back before a restart owes no start: the wait goes, Undo stays', async (t) => {
    const view = page(t);
    await settle();
    await view.toggle(true);
    assert.equal(view.result(), 'Saved · applies when Ouroboros next starts Claudexor · Undo');
    await view.toggle(false);
    assert.equal(view.result(), 'Saved · Undo', 'Off is what the running engine was started with');
    assert.equal(view.line().hidden, true);
});

test('Undo after a start restores the former choice, which waits for a start again', async (t) => {
    const view = page(t, { receiptStrings: true });
    await settle();
    await view.toggle(true);
    view.answers.current = OFFERED;
    await view.restart({ given: true });
    await view.undo();
    assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: true },
        { [CLAUDE_SOURCE_KEY]: false, if_unchanged: { [CLAUDE_SOURCE_KEY]: 't1' } }]);
    assert.equal(view.input().checked, false, 'wire old="false" decodes as Off');
    assert.match(view.result(), SAVED_WAIT);
    assert.match(view.line().textContent, /still offers Claude Code until it starts again/);
});

test('a status failure while Main uses Codex leaves a saved Off unverified and Undo usable', async (t) => {
    const view = page(t, { stored: true, receiptStrings: true, sources: OFFERED });
    await settle();
    await view.toggle(false);
    assert.match(view.line().textContent, /still offers Claude Code/);
    await view.restart({ given: true }, 'HTTP 503');
    assert.equal(view.input().checked, false);
    assert.equal(view.line().hidden, false);
    assert.match(view.line().textContent, UNREAD_STATUS);
    assert.doesNotMatch(view.line().textContent, /still offers Claude Code/);
    assert.match(view.result(), /applies when Ouroboros next starts Claudexor · Undo/);
    await view.undo();
    assert.equal(view.input().checked, true);
    assert.deepEqual(view.posts.at(-1), { [CLAUDE_SOURCE_KEY]: true, if_unchanged: { [CLAUDE_SOURCE_KEY]: 't1' } });
    assert.match(view.line().textContent, UNREAD_STATUS);
});

test('Undo unsets an absent choice and restores the launch origin only from readback', async (t) => {
    const view = page(t, { absent: true, launch: true, receiptStrings: true, sources: OFFERED });
    await settle();
    assert.match(view.line().textContent, /^On from the launch environment/);
    await view.toggle(false);
    assert.doesNotMatch(view.line().textContent, /from the launch environment/, 'the acknowledged saved choice owns the switch');
    assert.equal(view.settingsReads(), 1, 'the save receipt supplies the ordinary projection');
    await view.undo();
    assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: false },
        { unset: [CLAUDE_SOURCE_KEY], if_unchanged: { [CLAUDE_SOURCE_KEY]: 't1' } }]);
    assert.equal(view.settingsReads(), 2, 'one ordered GET discovers the uncovered launch choice');
    assert.equal(view.input().checked, true);
    assert.match(view.line().textContent, /^On from the launch environment/);
});

test('an empty write receipt in a stale tab reads the switch and does not invent Undo', async (t) => {
    const view = page(t);
    await settle();
    view.readback.change(true); // another tab already saved On; this tab still shows Off
    await view.toggle(true);
    assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: true }]);
    assert.equal(view.settingsReads(), 2);
    assert.equal(view.input().checked, true);
    assert.match(view.line().textContent, RESTART);
    assert.equal(view.section.querySelector('[data-setting-undo]'), null);
});

for (const failure of ['transport', 'document']) {
    test(`an inherited Undo with ${failure} readback failure stays unknown until a fresh read`, async (t) => {
        const view = page(t, { stored: null, launch: true, sources: OFFERED });
        await settle();
        assert.match(view.line().textContent, LAUNCH);
        await view.toggle(false);
        assert.equal(view.settingsReads(), 1);
        view.readback.failure = failure;
        await view.undo();
        assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: false },
            { unset: [CLAUDE_SOURCE_KEY], if_unchanged: { [CLAUDE_SOURCE_KEY]: 't1' } }]);
        assert.equal(view.settingsReads(), 2);
        assert.equal(view.input().disabled, true);
        assert.match(view.section.querySelector('[data-setting-meta]').textContent, /could not read.*current value/i);
        assert.equal(view.line().hidden, true, 'no stale origin, no restart advice based on the old value');
        assert.equal(view.section.querySelector('[data-setting-undo]'), null);

        view.readback.failure = '';
        view.env.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'accounts/claude' } });
        await settle();
        assert.equal(view.settingsReads(), 3);
        assert.equal(view.posts.length, 2, 'only the read retries');
        assert.equal(view.input().disabled, false);
        assert.equal(view.input().checked, true);
        assert.match(view.line().textContent, LAUNCH);
    });
}

test('an engine start that is not known keeps the wait and Undo, whatever the choice', async (t) => {
    const view = page(t);
    await settle();
    await view.restart(null);
    await view.toggle(true);
    await view.toggle(false);
    assert.equal(view.result(), 'Saved · applies when Ouroboros next starts Claudexor · Undo');
});

test('leaving Settings ends a seen result; the line under the row keeps the facts', async (t) => {
    const view = page(t);
    await settle();
    await view.toggle(true);
    const moveTo = async (page) => {
        view.env.window.dispatchEvent({ type: 'ouro:page-shown', detail: { page } });
        await settle();
    };
    await moveTo('settings');
    assert.match(view.result(), /^Saved · applies when/, 'still on Settings');
    await moveTo('chat');
    assert.equal(view.result(), '');
    assert.match(view.line().textContent, /was started without it\. Restart Claudexor above/);
});

test('the switch shows the value in force while the question is open', async (t) => {
    let decide;
    const view = page(t, { answer: () => new Promise((resolve) => { decide = resolve; }) });
    await settle();
    await view.toggle(true);
    assert.equal(view.input().checked, false, 'the press is put back while asking');
    assert.deepEqual(view.posts, []);
    decide(true);
    await settle();
    assert.deepEqual(view.posts, [{ [CLAUDE_SOURCE_KEY]: true }]);
    assert.equal(view.input().checked, true);
});

/** The card on the REAL status store: its Restart answers, and the sources read is held until the test lands it. */
function restartable(t, { stored = true } = {}) {
    forgetSettingRows();
    const env = setup(t);
    env.routes.set('/api/settings', () => response({ [CLAUDE_SOURCE_KEY]: stored, OUROBOROS_MODEL: 'claudexor::codex=gpt-test',
        USE_LOCAL_MAIN: false, _meta: { effects: { [CLAUDE_SOURCE_KEY]: 'next_task_engine' }, tokens: { [CLAUDE_SOURCE_KEY]: 't0' } } }));
    // Every start of this engine names the same facts: nothing in the status tells one from the next.
    const status = { daemon: running({ claude_model_source: { given: true } }), config_dir: '/home/agent', harnesses: [],
        profiles: {}, quota: [], reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    const world = { answer: WITHOUT, held: null, down: false, catalogReads: 0, sources: [], daemon: {}, facts: {} };
    const store = createClaudexorStatusStore({ doc: null, fetchImpl: async (_url, init = {}) => {
        const now = { ...status, ...world.facts, daemon: { ...status.daemon, ...world.daemon } };
        if (init.method === 'POST') return response({ status: now, restart: { stop: 'stopped', serving: !world.daemon.servingMode, error: null } });
        return world.down ? response({ error: 'gone' }, 503) : response(now);
    } });
    const section = env.document.createElement('section');
    env.mount.appendChild(section);
    const refresh = async () => { world.catalogReads += 1; };
    const offCatalog = watchEngineModelCatalog(store, { refresh, invalidate() {} });
    const card = mountClaudeModelSource(section, { store, refreshCatalog: refresh, fetchImpl: (url, { signal }) => {
        assert.equal(url, SOURCES_QUERY);
        world.sources.push(signal);
        return world.held ? new Promise((resolve) => { world.land = resolve; }) : Promise.resolve(world.answer);
    } });
    t.after(() => { card.dispose(); offCatalog(); store.dispose(); });
    const line = () => section.querySelector('[data-claude-source-line]').textContent;
    return { world, store, line, card, env };
}

test('after Restart the former engine answer does not stay while the new one is slow, even when the status reads the same', async (t) => {
    const view = restartable(t);
    await view.store.refresh();
    await settle();
    assert.match(view.line(), /started with Claude Code on but lists no Claude Code models/);
    view.world.held = true;
    assert.equal((await view.store.restart('token-a')).ok, true);
    assert.match(view.line(), READING);
    assert.equal(view.world.catalogReads, 1, 'shared catalog refresh does not await this card’s read');
    view.world.land(OFFERED);
    await settle();
    assert.match(view.line(), NAMED);
    assert.equal(view.world.catalogReads, 1);
    // A restart re-reads the catalog even when what is offered did not change: the new engine may list other models.
    view.world.held = false;
    view.world.answer = OFFERED;
    await view.store.restart('token-b');
    await settle();
    assert.match(view.line(), NAMED);
    assert.equal(view.world.catalogReads, 2);
    // An identical status read is no new engine.
    await view.store.refresh();
    await settle();
    assert.equal(view.world.catalogReads, 2);
});

test('an engine still recovering after Restart is asked for no list; once it serves its sources are read, once', async (t) => {
    const { world, store, line, env } = restartable(t);
    world.daemon = { claude_model_source: { given: false } };
    await store.refresh();
    await settle();
    assert.match(line(), /started without it\. Restart Claudexor above/);
    const asked = () => [world.sources.length, world.catalogReads];
    const [own, shared] = asked();
    world.daemon = { servingMode: 'recovery_only' };  // the new start took the choice and still recovers
    await store.restart('once');
    await settle();
    assert.match(line(), RECOVERY);
    await store.refresh();
    env.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'accounts/claude' } });
    await settle();
    assert.match(line(), RECOVERY);
    assert.deepEqual(asked(), [own, shared], 'it has nothing to list yet');
    world.daemon = { servingMode: null };  // the read of its mode is lost: its refusals name the recovery, then time out too
    for (const error of ['daemon_recovery_only', 'daemon_unreachable']) {
        world.facts = { reads: { catalog: 'failed', accounts: 'failed', quota: 'failed' },
            facets: { catalog: { error }, accounts: { error }, quota: { error } } };
        await store.refresh();
        await settle();
        assert.match(line(), RECOVERY, error);
        assert.deepEqual(asked(), [own, shared], `${error}: its recovery is not over`);
    }
    world.daemon = { servingMode: 'normal' };
    world.facts = {};
    world.answer = OFFERED;
    await store.refresh();
    await store.refresh();
    await settle();
    assert.match(line(), NAMED);
    assert.deepEqual(asked(), [own + 1, shared + 1]);
});

test('a status that stops reading ends the engine words until it reads again', async (t) => {
    const view = restartable(t);
    view.world.answer = OFFERED;
    await view.store.refresh();
    await settle();
    assert.match(view.line(), NAMED);
    view.world.down = true;
    await view.store.refresh();
    await settle();
    assert.match(view.line(), UNREAD_STATUS);
    view.world.down = false;
    view.world.held = true;
    await view.store.refresh();
    assert.match(view.line(), READING);
    view.world.land(OFFERED);
    await settle();
    assert.match(view.line(), NAMED);
});

test('saved Off waits for the catalog after Restart even when Main uses Codex', async (t) => {
    const view = restartable(t, { stored: false });
    view.world.answer = OFFERED;
    await settle();
    assert.equal(view.line(), '', 'no engine status at first opening');
    await view.store.refresh();
    await settle();
    assert.match(view.line(), /still offers Claude Code/);
    const readsBeforeRestart = view.world.catalogReads;
    view.world.held = true;
    assert.equal((await view.store.restart('token-off')).ok, true);
    assert.match(view.line(), READING);
    assert.equal(view.world.catalogReads, readsBeforeRestart + 1);
    view.world.land(WITHOUT);
    await settle();
    assert.equal(view.line(), '', 'the fresh read confirms the source is absent; Off alone is enough');
    assert.equal(view.world.catalogReads, readsBeforeRestart + 1);
});

test('sources reads join, expire, and cannot repaint an unmounted card or a replaced engine', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { world, store, card, env, line } = restartable(t);
    await store.refresh();
    await settle();
    world.held = true;
    const first = card.readSources();
    env.window.dispatchEvent({ type: 'ouro:settings-page-shown', detail: { path: 'accounts/claude' } });
    assert.equal(card.readSources(), first);
    await settle();
    assert.equal(world.sources.length, 2, 'one initial read plus one shared manual/show read');
    const preRestart = world.sources.at(-1), staleReply = world.land;
    await store.restart('once');
    await settle();
    assert.equal(preRestart.aborted, true);
    assert.equal(world.sources.length, 3);
    staleReply(OFFERED);
    await first;
    assert.match(line(), READING);
    t.mock.timers.tick(MODEL_CATALOG_TIMEOUT_MS);
    await settle();
    assert.equal(world.sources.at(-1).aborted, true);
    assert.match(line(), /Could not read which model sources/);
    const late = card.readSources();
    await settle();
    const beforeDispose = line();
    card.dispose();
    assert.equal(world.sources.at(-1).aborted, true);
    world.land(OFFERED);
    await late;
    assert.equal(line(), beforeDispose);
});

test('a restart on another provider page refreshes the shared catalog after the Claude card unmounts', async (t) => {
    const { world, store, card } = restartable(t);
    await store.refresh();
    await settle();
    card.dispose();
    const before = world.sources.length;
    await store.restart('another-provider');
    await settle();
    assert.deepEqual([world.sources.length, world.catalogReads], [before, 1]);
    await store.refresh();
    assert.equal(world.catalogReads, 1, 'an identical status observation does not refresh again');
});

test('a direct catalog read started before an engine change cannot replace its later shared result', async () => {
    let land;
    const catalog = createModelCatalogStore({ readRemote: async () => [], readCatalog: () => new Promise(resolve => { land = resolve; }) });
    catalog.adopt({ ...WITHOUT, items: [] });
    const prior = catalog.read({ force: true });
    catalog.invalidateEngine();
    assert.equal(catalog.catalog().sources_read_state, 'stale');
    catalog.adopt({ ...OFFERED, items: [] });
    land({ ...WITHOUT, items: [] });
    await prior;
    assert.deepEqual(catalog.catalog().model_sources, OFFERED.model_sources);
});
