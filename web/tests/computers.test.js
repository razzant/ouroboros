// Where agent sessions run (computers.js) and what a session on another engine says (remote_sessions.js): the engines'
// state, an agent's own Engine, a card's Details and foot line matched by its delegated run, the outage line under the
// bar and the Panic lines — every time conditional, every unconfirmed fact a word beside the ring. A room keeps its model
// and has no placement of its own no "+" section, no capsule switch.
import assert from 'node:assert/strict';
import test from 'node:test';
import * as computersModule from '../modules/computers.js';
import {
    LOCAL, ORDER_SENTENCE, THIS_COMPUTER, agentComputerOptions, computerMarkHtml, computersFromSettings, computersOf,
    withAgentComputer,
} from '../modules/computers.js';
import {
    APPLIES_NOW, changeWords, createRemoteSessions as mountRemoteSessions, endWords, failedPressWords, fileSizeWords, hhmm, outageWords, panicLines,
    pressWords, sentWords, sessionLine, sessionRows, sizeWords, startedByWords, stillToComeWords,
} from '../modules/remote_sessions.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';
import { defaultChoices } from '../modules/settings_computers.js';

// The host's whole listing (gateway/engine_connections.py _listing): every member, its stop ledger read. The scenes
// below give only what they are about; `raw` answers (a failed or malformed listing) go through as they are.
const whole = new WeakMap();
function wholeListing(api) {
    if (!api?.engineConnections || api.raw) return api;
    if (!whole.has(api)) {
        whole.set(api, { ...api, engineConnections: async (...args) => {
            const body = await api.engineConnections(...args);
            return body && typeof body === 'object'
                ? { stop_ledger_read: true, this_computer: 'MacBook Pro', connections: [], sessions: [], panic: [], places: [], ...body } : body;
        } });
    }
    return whole.get(api);
}
const createRemoteSessions = (options) => mountRemoteSessions({ ...options, api: wholeListing(options.api) });

const STATE = { computers: { this_computer: 'MacBook Pro', new_sessions: '', agents: { reviewer: 'vps' }, order: ORDER_SENTENCE,
    engines: [{ name: 'vps', label: 'build-box', enabled: true, trusted: true }, { name: 'lab', label: 'lab-gpu', enabled: true, trusted: false }] } };
const at = (h, m) => new Date(2026, 10, 20, h, m, 0).getTime() / 1000;

test('the engines\' state reads whole or not at all, and the built-in engine is This Mac', () => {
    const computers = computersOf(STATE);
    assert.equal(computersOf({}), null, 'an unread state is never "This computer"');
    assert.equal(THIS_COMPUTER, 'This computer');
    assert.equal(ORDER_SENTENCE, 'Who decides where it runs: a request in chat first, then the agent, then Settings.');
    assert.deepEqual(computers.engines.map((entry) => [entry.name, entry.trusted]), [['vps', true], ['lab', false]]);
    assert.match(computerMarkHtml('vps', computers), /data-computer="vps".*<svg[^>]*data-glyph="fluent".*build-box/s);
    assert.match(computerMarkHtml('', computers), /data-computer="local".*This computer/s);
    for (const gone of ['createRoomComputer', 'roomComputerSection', 'roomPlacement', 'roomChoiceOf', 'MAIN_ROOM_KEY']) {
        assert.equal(computersModule[gone], undefined, `${gone}: no room level`);
    }
});

test('an agent\'s Engine offers its own choice, and the map changes one agent', () => {
    const computers = computersFromSettings({ OUROBOROS_ENGINE_CONNECTIONS: '[{"name":"vps","label":"build-box","trusted":true,"enabled":false},{"name":"lab","label":"lab-gpu"}]',
        OUROBOROS_ENGINE_TRUST: '{"vps":{"store":"store-fixture","principal":"SHA256:fixture-host-key/1000"}}', OUROBOROS_SUBAGENT_COMPUTERS: '{"a":"vps"}', OUROBOROS_NEW_SESSIONS_COMPUTER: 'vps' });
    assert.deepEqual(computers.agents, { a: 'vps' });
    assert.deepEqual(agentComputerOptions(computers, 'gone').map((option) => option.label), ['As in Settings · build-box', 'This computer',
        'build-box · takes no new sessions', 'lab-gpu · needs your trust', 'gone · no longer saved']);
    assert.deepEqual(withAgentComputer({ a: 'vps' }, 'b', 'local'), { a: 'vps', b: 'local' });
    assert.deepEqual(withAgentComputer({ a: 'vps' }, 'a', ''), { a: '' }, 'a draft distinguishes clearing from no edit');
});

test('the explicit local default from Settings readback selects This computer just like the legacy blank', () => {
    const key = computersModule.NEW_SESSIONS_KEY;
    assert.equal(defaultChoices({ [key]: 'studio' }).saved, 'studio');
    for (const value of ['', LOCAL]) {
        const { saved, choices } = defaultChoices({ [key]: value });
        assert.deepEqual(choices.find((choice) => choice.value === saved), { value: LOCAL, label: THIS_COMPUTER });
    }
});

const SESSION = { invocation_id: 'inv-1', run_id: 'run-9', computer: 'vps', policy: 'stop', finish_until: null, period_sec: 900,
    ends_at: at(18, 53), boundary: 'cgroup', change: null, confirmed: true, ended: '', unreachable_since: null, engine_not_running: false, stop_owed: false,
    started_by: 'install-a1', started_here: true, state: 'running', returned: null,
    sent: { files: 2318, bytes: 41_000_000, inputs: 0, instructions_bytes: 12_000, at: at(18, 32) },
    files_waiting: [{ path: 'build.log', bytes: 48_000, reason: 'too large' }] };

test('a session\'s words are conditional: no later than, not confirmed yet, the engine\'s own promise', () => {
    assert.equal(hhmm(at(18, 53)), '18:53');
    assert.equal(hhmm(null), '');
    assert.equal(endWords(SESSION, 'build-box'), 'Permission ends at 18:53; if the build-box engine is running, it stops this work');
    assert.equal(endWords({ ...SESSION, confirmed: false, ends_at: null }, 'build-box'), 'its end is not confirmed yet');
    assert.equal(endWords({ ...SESSION, engine_not_running: true }, 'build-box'),
        'engine not running on build-box — work there may continue, not confirmed');
    assert.equal(sessionLine(SESSION, 'build-box'), null, 'a session that answers needs no line');
    assert.deepEqual(sessionLine({ ...SESSION, stop_owed: true }, 'build-box'),
        { chip: 'Stop asked, not confirmed', check: true, text: 'Permission ends at 18:53; if the build-box engine is running, it stops this work' });
    assert.match(sessionLine({ ...SESSION, unreachable_since: at(18, 38) }, 'build-box').text, /^No answer since 18:38 · Permission ends at 18:53/);
    assert.equal(sessionLine({ ...SESSION, ended: 'expired', stop_owed: true }, 'build-box'), null, 'an ended session claims nothing more');
    const rows = sessionRows(SESSION, { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 });
    assert.deepEqual(rows.map(([label]) => label),
        ['Runs on', 'If MacBook Pro goes silent', 'Sent', 'Still to come', 'Started by', 'Files']);
    assert.equal(rows[2][1], '2,318 files (41 MB), the task&#39;s instructions with the memory '
        + 'they carry (12 KB) · 18:32');
    assert.equal(rows[3][1], 'Its changed files and outputs, when it ends; 1 file still on build-box (below)');
    assert.match(rows[4][1], /Ouroboros on MacBook Pro · 18:32/);
    assert.match(rows[0][1], /build-box.* · stops no later than 18:53:00$/s);
    assert.match(sessionRows({ ...SESSION, confirmed: false, ends_at: null })[0][1], /deadline not confirmed yet$/);
    assert.match(rows[1][1], /aria-checked="true" data-remote-policy="stop">Stop after 15 min</);
    assert.match(rows[1][1], /data-remote-policy="finish_until" data-until="\d+">Finish on its own until 21:00</);
    assert.ok(rows[1][1].includes(APPLIES_NOW));
    const policyNote = (extra) => sessionRows({ ...SESSION, ...extra }, { computers: computersOf(STATE) })[1][1]
        .match(/<span class="remote-session-note">([^<]*)<\/span>/)[1];
    assert.equal(policyNote({ confirmed: false }), `${APPLIES_NOW} Its end is not confirmed yet.`);
    assert.equal(policyNote({ engine_not_running: true }),
        `${APPLIES_NOW} Engine not running on build-box — work there may continue, not confirmed.`);
    assert.match(rows[5][1], /build\.log<\/span> · 48 KB · too large/);
    assert.match(rows[5][1], /data-remote-release="inv-1">Let them go</);
    const elsewhere = sessionRows({ ...SESSION, started_here: false, started_by: 'f3c9a1b27d', files_waiting: [],
        returned: { state: 'applied', changed_files: 3, ignored: 1, evidence_files: 0, at: at(19, 5) } }, { nowMs: at(18, 40) * 1000 });
    assert.equal(elsewhere.find(([label]) => label === 'Still to come')[1], 'Nothing; came back at 19:05: 3 changed files, 1 output');
    assert.match(elsewhere.find(([label]) => label === 'Started by')[1], /another Ouroboros \(f3c9a1b2\) · 18:32/);
    assert.equal(sizeWords(2_400_000), '2 MB');
    assert.deepEqual(sessionRows({ ...SESSION, ended: 'expired', files_waiting: [] }).map(([label]) => label),
        ['Runs on', 'Sent', 'Still to come', 'Started by'],
        'an ended session offers no choice for its silence');
});

test('remote session clauses translate before inserting literal machine labels, times and engine codes', async (t) => {
    const { applyPayload, currentPayload, pendingMisses, setMissTransport } = await import('../modules/i18n.js');
    const previous = currentPayload();
    setMissTransport(async () => null);
    t.after(() => { applyPayload(previous); setMissTransport(null); });
    applyPayload({ language: 'fr', entries: {
        'Permission ends at {time}; if the {where} engine is running, it stops this work': { text: 'Fin {time}; arrêt sur {where}' },
        'stops no later than {time}': { text: 'au plus tard {time}' },
        'its engine did not accept the renewal ({code}); {deadline}': { text: 'Refus {code}; {deadline}' },
        'its deadline there is in a state this computer does not know ({state})': { text: 'État inconnu ({state})' },
        'ended there ({code})': { text: 'Terminé ({code})' },
        '{count} files': { text: '{count} fichiers' },
        '{count} attached input': { text: '{count} pièce jointe' },
        '{size} MB': { text: '{size} Mo' }, '{size} KB': { text: '{size} Ko' },
        "{files} ({bytes}), the task's instructions with the memory they carry ({instructions}) and {inputs}":
            { text: '{inputs} ; instructions ({instructions}) ; {files} ({bytes})' },
        'size unknown': { text: 'taille inconnue' },
        'another Ouroboros ({starter})': { text: 'autre Ouroboros ({starter})' },
        '{where} unreachable since {since} · {status}': { text: 'Depuis {since}, {where} : {status}' },
        'when it stops {what} is not confirmed yet': { text: 'fin inconnue pour {what}' },
        'this work': { text: 'ce travail' },
        '{n} sessions on {where}: stop asked, not confirmed': { text: '{where} : arrêt demandé pour {n} sessions' },
        'the last stops no later than {last}': { text: 'dernier arrêt avant {last}' },
        'Its list of changed files never came back, and you let its files go': { text: 'Liste absente, fichiers abandonnés' },
        'File return not confirmed yet; {waiting}': { text: 'Retour incertain : {waiting}' },
        '{files} still on {where} (below)': { text: 'sur {where} : {files}' },
        'files this computer cannot name': { text: 'des fichiers inconnus' },
    } });
    const where = 'build<literal>&box';
    const code = 'engine<literal>&code';
    const session = { ...SESSION, computer: where, refused_code: code };
    const facts = (extra) => sessionRows({ ...session, ...extra })[0][1];
    assert.equal(endWords(session, where), `Fin 18:53; arrêt sur ${where}`);
    assert.match(facts(), /Refus engine&lt;literal&gt;&amp;code; au plus tard 18:53:00$/);
    assert.match(facts({ deadline_state: 'unknown', deadline_word: code }), /État inconnu \(engine&lt;literal&gt;&amp;code\)$/);
    assert.match(facts({ ended: code }), /Terminé \(engine&lt;literal&gt;&amp;code\)$/);
    assert.equal(sentWords({ ...SESSION.sent, inputs: 1 }), '1 pièce jointe ; instructions (12 Ko) ; 2,318 fichiers (41 Mo) · 18:32');
    assert.equal(fileSizeWords(null), 'taille inconnue');
    assert.equal(startedByWords({ started_here: false, started_by: '<raw>&id' }), 'autre Ouroboros (<raw>&id)');
    assert.equal(outageWords({ ...session, confirmed: false, unreachable_since: at(18, 38) }, where),
        `Depuis 18:38, ${where} : fin inconnue pour ce travail`);
    assert.deepEqual(panicLines([{ computer: where, unconfirmed: 2, latest_end: at(18, 53) }]),
        [`${where} : arrêt demandé pour 2 sessions; dernier arrêt avant 18:53:00`]);
    assert.equal(stillToComeWords({ deliveryOnly: true, returned: { state: 'unlisted', outcome: 'released' } }), 'Liste absente, fichiers abandonnés');
    assert.equal(stillToComeWords({ ...session, returned: undefined }, [{ path: '' }]), `Retour incertain : sur ${where} : des fichiers inconnus`);
    assert.ok(!pendingMisses().some(key => key.includes('<literal>') || key.includes('18:53')));
});

test('a deadline the engine is enforcing, one that ended the run, one that came before it began, and a state it never named', () => {
    const enforcing = { ...SESSION, deadline_state: 'enforcing' };
    assert.equal(endWords(enforcing, 'build-box'), 'build-box is stopping it: its deadline came');
    assert.deepEqual(sessionLine(enforcing, 'build-box'), { chip: 'Stopping', check: true, text: 'build-box is stopping it: its deadline came' });
    assert.match(sessionRows(enforcing, { computers: computersOf(STATE) })[0][1], /build-box is stopping it: its deadline came$/);
    const unknown = sessionRows({ ...SESSION, deadline_state: 'unknown', deadline_word: 'paused' }, { computers: computersOf(STATE) });
    assert.match(unknown[0][1], /its deadline there is in a state this computer does not know \(paused\)$/, 'said as unknown, never guessed');
    const ended = (extra) => sessionRows({ ...SESSION, files_waiting: [], ...extra })[0][1];
    assert.match(ended({ ended: 'expired', deadline_state: 'expired' }), /stopped there by its deadline$/);
    assert.match(ended({ ended: 'cancelled', end_cause: 'deadline', enforcement: { result: 'unresolved', reason: 'a process of another user' } }),
        /stopped there by its deadline · the server could not confirm every process stopped \(a process of another user\)$/);
    assert.match(ended({ ended: 'cancelled', end_cause: 'deadline', enforcement: { result: 'confirmed', reason: '' } }),
        /stopped there by its deadline · the server confirmed its processes are gone$/);
    assert.match(ended({ ended: 'cancelled', end_cause: 'deadline_queued' }), /its deadline passed while it waited in the queue there; nothing ran$/);
    assert.match(ended({ ended: 'cancelled', end_cause: 'deadline_before_run' }), /its deadline ended it there before its run began$/);
    for (const cause of ['deadline_ended', 'deadline_before_start']) {
        assert.match(ended({ ended: 'cancelled', end_cause: cause }), /its deadline ended it there$/, cause);
    }
    assert.match(ended({ ended: 'interrupted' }), /interrupted there when its engine restarted; not started again$/);
    assert.match(ended({ ended: 'closed', deadline_state: 'closed' }), /ended there$/);
    assert.match(ended({ ended: 'odd-word' }), /ended there \(odd-word\)$/);
    assert.equal(sessionLine({ ...enforcing, ended: 'expired' }, 'build-box'), null, 'an ended session claims nothing more');
});

test('round 4: a start its engine accepted nothing for, a normal end with a remainder, and a renewal it did not accept', () => {
    const ended = (extra) => sessionRows({ ...SESSION, files_waiting: [], ...extra })[0][1];
    for (const code of ['run_deadline_passed', 'run_deadline_unsupported']) {
        assert.match(ended({ ended: code }), new RegExp(`its engine accepted nothing there \\(${code}\\); nothing ran$`), code);
    }
    // An earlier version also ended a start's record with these codes: neither says nothing ran.
    assert.match(ended({ ended: 'run_deadline_expired' }), /its deadline ended it there \(run_deadline_expired\)$/);
    assert.match(ended({ ended: 'run_deadline_record_unavailable' }),
        /could not keep its deadline record there \(run_deadline_record_unavailable\)$/);
    const remainder = { result: 'unresolved', reason: "left after the run's normal terminal: pid 4242 not ruled out" };
    assert.match(ended({ ended: 'closed', deadline_state: 'closed', enforcement: remainder }), /· ended there$/,
        'a remainder after a normal end is not a failed stop');
    const refused = { ...SESSION, refused_code: 'run_deadline_frozen' };
    assert.match(sessionRows(refused, { computers: computersOf(STATE) })[0][1],
        /its engine did not accept the renewal \(run_deadline_frozen\); stops no later than \d\d:\d\d:\d\d$/);
    const line = sessionLine(refused, 'build-box');
    assert.equal(line.chip, 'Unconfirmed');
    assert.match(line.text, /^Renewal not accepted there \(run_deadline_frozen\) · Permission ends at \d\d:\d\d; if the build-box engine is running, it stops this work$/);
    assert.equal(sessionLine({ ...refused, stop_owed: true }, 'build-box').chip, 'Stop asked, not confirmed', 'an owed stop says itself first');
});

test('the outage line and the Panic lines say when, and only what the engine confirmed', () => {
    const silent = { ...SESSION, unreachable_since: at(18, 38) };
    assert.equal(outageWords(silent, 'build-box', at(18, 42) * 1000),
        'build-box unreachable since 18:38 · its engine promised to stop this work by 18:53, in 11 min; not confirmed');
    assert.equal(outageWords({ ...silent, stop_owed: true }, 'build-box', at(18, 43) * 1000),
        'build-box unreachable since 18:38 · stop not confirmed, its engine promised to stop this work by 18:53, in 10 min; not confirmed');
    assert.equal(outageWords({ ...silent, confirmed: false, ends_at: null }, 'build-box'),
        'build-box unreachable since 18:38 · when it stops this work is not confirmed yet');
    assert.equal(outageWords(SESSION, 'build-box'), '', 'a computer that answers has no outage');
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 2, finishing: 1, latest_end: at(23, 30) },
        { computer: 'lab', unconfirmed: 1, finishing: 0, latest_end: null }, { computer: 'idle', unconfirmed: 0, finishing: 0, latest_end: null }],
    (name) => ({ vps: 'build-box' }[name] || name)), ['2 sessions on build-box: stop asked, not confirmed; 1 allowed to finish on their own; the last stops no later than 23:30:00',
        '1 session on lab: stop asked, not confirmed']);
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 1, finishing: 0, latest_end: at(18, 53) }], () => 'build-box'),
        ['1 session on build-box: stop asked, not confirmed; the last stops no later than 18:53:00']);
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 3, finishing: 2, latest_end: null, ends_unknown: 3 }], () => 'build-box'),
        ['3 sessions on build-box: stop asked, not confirmed; 2 allowed to finish on their own; when the last stops is not confirmed yet'],
        'the count allowed to finish and the group\'s overall stop limit are said separately, each only when known');
});

test('a room\'s card shows its session\'s facts by its delegated run, the foot line while unconfirmed, and the outage under the bar', async (t) => {
    const env = setup(t);
    const page = new NodeStub('div');
    const note = new NodeStub('div'); note.className = 'chat-page-note';
    page.appendChild(note);
    env.document.body.appendChild(page);
    const card = (runId) => {
        const root = new NodeStub('div');
        const details = new NodeStub('div'); details.className = 'chat-live-details';
        details.appendChild(new NodeStub('div'));
        const foot = new NodeStub('div'); foot.className = 'chat-live-foot';
        root.append(details, foot);
        page.appendChild(root);
        return { root, footEl: foot, items: [{ activity: { run_id: runId } }] };
    };
    const records = new Map([['a', card('run-9')], ['b', card('run-other')]]);
    const silent = { ...SESSION, unreachable_since: at(18, 38), stop_owed: true };
    const calls = [];
    let listed = [silent];
    const api = { engineConnections: async () => { calls.push('read'); return { connections: [], sessions: listed, panic: [] }; },
        engineConnectionCheck: async (name) => { calls.push(`check ${name}`); return { ok: false }; },
        remoteSessionPermission: async (invocation, body) => { calls.push(['permission', invocation, body]);
            return { outcome: 'unreachable', message: 'no tunnel' }; } };
    const remote = createRemoteSessions({ page, records, latest: () => STATE, api, win: null });
    try {
        remote.update();
        await new Promise((resolve) => setImmediate(resolve));
        const [a, b] = records.values();
        assert.ok(a.root.querySelector('.remote-session-facts'), 'the matched card holds its facts');
        assert.equal(b.root.querySelector('.remote-session-facts'), null, 'another run\'s card holds none');
        const line = a.footEl.querySelector('.remote-session-line');
        assert.match(line.textContent, /Stop asked, not confirmed.*No answer since 18:38/s);
        assert.ok(line.querySelector('.status-mark'), 'the ring says it with the word, never colour alone');
        assert.match(note.textContent, /build-box unreachable since 18:38 · stop not confirmed, its engine promised to stop this work by 18:53/);
        await page.fire('click', { target: note.querySelector('[data-remote-check]') });
        assert.ok(calls.includes('check vps'));
        await new Promise((resolve) => setImmediate(resolve));  // the read that Check asks for has answered
        const gated = a.root.querySelector('[data-remote-policy="finish_until"]');
        assert.equal(gated.disabled, true, 'a session whose stop was asked offers no choice of its silence');
        await page.fire('click', { target: gated });
        assert.equal(calls.find((call) => call[0] === 'permission'), undefined, 'and a press there sends nothing');
        listed = [{ ...silent, stop_owed: false }];
        await page.fire('click', { target: note.querySelector('[data-remote-check]') });
        await new Promise((resolve) => setImmediate(resolve));
        const finish = a.root.querySelector('[data-remote-policy="finish_until"]');
        assert.equal(finish.disabled, false);
        await page.fire('click', { target: finish });
        assert.deepEqual(calls.find((call) => call[0] === 'permission').slice(0, 2), ['permission', 'inv-1']);
        assert.match(a.root.querySelector('[data-remote-result]').textContent, /^Not applied: its computer did not answer \(no tunnel\)\.$/,
            'a refusal is said beside the choice, which keeps what the engine holds');
    } finally { remote.destroy(); }
    assert.equal(note.querySelector('.remote-outage'), null, 'the line leaves with its room');
});

// ---- One remote helper from its one start to its confirmed stop and its result (#3404) -------------------------------

/** A card in `page`: its details, one delegated line per run (head and time), its foot. */
function cardWithRuns(page, runs) {
    const root = new NodeStub('div');
    root.innerHTML = '<div class="chat-live-details"><div class="chat-live-facts"></div></div>'
        + runs.map((id) => `<div class="chat-live-line" data-run-id="${id}"><div class="chat-live-line-head">`
            + '<span class="chat-live-line-time">18:40</span></div></div>').join('')
        + '<div class="chat-live-foot"></div>';
    page.appendChild(root);
    return { root, footEl: root.querySelector('.chat-live-foot'), items: runs.map((run_id) => ({ activity: { run_id } })) };
}
function roomPage(env) {
    const page = new NodeStub('div');
    const note = new NodeStub('div'); note.className = 'chat-page-note';
    page.appendChild(note);
    env.document.body.appendChild(page);
    return { page, note };
}
const settle = () => new Promise((resolve) => setImmediate(resolve));
const markOf = (root, id) => root.querySelector(`[data-run-id="${id}"]`).querySelector('.remote-run-place');

test('a group promises what each of its sessions does; a weaker or unsaid boundary is never "it stops this work"', () => {
    const silent = { ...SESSION, unreachable_since: at(18, 38) };
    const other = { ...silent, invocation_id: 'inv-2', run_id: 'run-10', ends_at: at(19, 10) };
    assert.equal(outageWords([silent, other], 'build-box', at(18, 42) * 1000),
        'build-box unreachable since 18:38 · its engine promised to stop these 2 sessions by 19:10, in 28 min; not confirmed');
    assert.equal(outageWords([silent, { ...other, confirmed: false, ends_at: null }], 'build-box'),
        'build-box unreachable since 18:38 · when it stops these 2 sessions is not confirmed yet', 'one unknown end: none is said');
    assert.equal(outageWords([silent, { ...other, boundary: '' }], 'build-box'),
        'build-box unreachable since 18:38 · when it stops these 2 sessions is not confirmed yet', 'nor with an unsaid boundary');
    assert.equal(outageWords([silent, { ...other, stop_requested: true }], 'build-box', at(18, 42) * 1000).includes('stop not confirmed'), true);
    assert.equal(endWords({ ...SESSION, boundary: 'marker' }, 'build-box'), 'Permission ends at 18:53; the build-box engine then '
        + 'stops only its marked processes, and work started through other services may go on');
    assert.equal(endWords({ ...SESSION, boundary: '' }, 'build-box'),
        'Permission ends at 18:53; whether the build-box engine then stops all of this work is not confirmed');
    assert.match(sessionRows({ ...SESSION, boundary: '' })[0][1], /its deadline there is 18:53:00; whether all of it stops then is not confirmed$/);
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 2, finishing: 0, latest_end: null, ends_unknown: 1 }], () => 'build-box'),
        ['2 sessions on build-box: stop asked, not confirmed; when the last stops is not confirmed yet']);
    assert.deepEqual(panicLines([{ computer: '', unconfirmed: 1, finishing: 0, latest_end: null, ends_unknown: 1 }], () => ''),
        ['1 session on a computer whose record cannot be read: stop asked, not confirmed; when the last stops is not confirmed yet'],
        'a session whose permission cannot be read is counted, never dropped or given a time');
});

test('a Stop asked is an intent: said as asked and not confirmed, and the choice of its silence is gone', () => {
    const asked = { ...SESSION, stop_requested: true };
    assert.deepEqual(sessionLine(asked, 'build-box'), { chip: 'Stop asked, not confirmed', check: true,
        text: 'Permission ends at 18:53; if the build-box engine is running, it stops this work' });
    const row = sessionRows(asked, { computers: computersOf(STATE) })[1][1];
    assert.match(row, /data-remote-policy="finish_until" data-until="\d+" disabled>/);
    assert.match(row, /aria-live="polite">Its Stop was asked: nothing lengthens it any more\.</);
    assert.match(sessionRows(SESSION, { computers: computersOf(STATE), panicked: true })[1][1], /data-remote-policy="stop" disabled>/,
        'this page\'s Panic asked it too');
});

test('a press keeps its own meaning: confirmed, not applied and why, sent and not confirmed, or no answer at all', () => {
    assert.equal(pressWords({ outcome: 'set', view: {} }), '', 'a confirmed choice shows itself');
    assert.equal(pressWords({ outcome: 'unconfirmed', code: 'daemon_unreachable' }),
        'Sent, not confirmed: its answer did not come; the next read says whether it applies (daemon_unreachable).');
    assert.equal(pressWords({ outcome: 'stopping' }), 'Not applied: its Stop was asked.');
    assert.equal(pressWords({ outcome: 'pending' }),
        'Not applied: an earlier change sent there is not confirmed yet; the next read settles it.', 'one set at a time');
    assert.equal(pressWords({ outcome: 'refused', code: 'run_deadline_frozen' }), 'Not applied: its engine refused it (run_deadline_frozen).');
    assert.equal(failedPressWords(Object.assign(new Error('its stop was asked'), { status: 409 })), 'Not applied: its stop was asked');
    assert.equal(failedPressWords(new TypeError('Failed to fetch')),
        'Not confirmed: its answer did not come (Failed to fetch); the next read says what holds there.');
    assert.match(failedPressWords(Object.assign(new Error('HTTP 502'), { status: 502 })), /^Not confirmed:/, 'a fault after it may have left');
    const sent = { policy: 'finish_until', finish_until: at(23, 30), state: 'unconfirmed', code: 'unconfirmed', at: at(18, 40) };
    assert.equal(changeWords(sent), 'Finish on its own until 23:30, sent at 18:40: its answer did not come, so it is not '
        + 'confirmed; the next read says whether it applies.');
    assert.equal(changeWords({ ...sent, state: 'not_applied', code: 'conflict' }), 'Finish on its own until 23:30, asked at 18:40: '
        + 'not applied there (conflict).');
    assert.equal(changeWords({ ...sent, state: 'unknown', code: 'moved' }), 'Finish on its own until 23:30, sent at 18:40: '
        + 'whether it applied there is not known; the deadline there has moved on since.', 'never said applied or refused');
    const rows = sessionRows({ ...SESSION, change: sent }, { computers: computersOf(STATE), nowMs: at(18, 41) * 1000 });
    assert.match(rows[1][1], /aria-checked="true" data-remote-policy="stop">/, 'the choice shown is the one the engine confirmed');
    assert.match(rows[1][1], /data-tone="danger">Finish on its own until 23:30, sent at 18:40/);
    const waiting = sessionRows(SESSION, { computers: computersOf(STATE), asking: true })[1][1];
    assert.match(waiting, /aria-busy="true" disabled/);
    assert.match(waiting, /aria-live="polite">Applying…</);
});

test('a waiting file without a known size says so, a real 0 is 0 B, and an unreadable hold record is never a file name', () => {
    assert.equal(fileSizeWords(null), 'size unknown');
    assert.equal(fileSizeWords(undefined), 'size unknown');
    assert.equal(fileSizeWords(0), '0 B');
    const files = [{ path: 'build/trace.zip', bytes: null, reason: 'too large' }, { path: 'empty.log', bytes: 0, reason: 'no room on this computer' },
        { path: 'old.bin', reason: 'too large' }, { path: '', bytes: null, reason: '' }];
    const rows = new Map(sessionRows({ ...SESSION, files_waiting: files }, { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 }));
    assert.match(rows.get('Files'), /build\/trace\.zip<\/span> · size unknown · too large/);
    assert.match(rows.get('Files'), /empty\.log<\/span> · 0 B · no room on this computer/);
    assert.match(rows.get('Files'), /old\.bin<\/span> · size unknown · too large/);
    assert.equal((rows.get('Files').match(/<li>/g) || []).length, 3, 'the unreadable row is no file of the list');
    assert.match(rows.get('Files'), /This computer could not read its record of what waits there\./);
    assert.match(rows.get('Files'), /data-remote-release="inv-1">Let them go</);
    assert.equal(rows.get('Still to come'), 'Its changed files and outputs, when it ends; 3 files still on build-box (below)');
    assert.equal(stillToComeWords({ ...SESSION, ended: 'completed' }, [{ path: '', bytes: null, reason: '' }], 'build-box'),
        'files this computer cannot name still on build-box (below)');
});

test('an ordinary output can be kept before the full collection receipt, without a guessed time', () => {
    const partial = { ...SESSION, ended: 'completed', returned: { state: 'outputs_returned', ignored: 1, at: null } };
    assert.equal(stillToComeWords(partial), '1 output came back (time unknown); full return not confirmed');
    assert.equal(stillToComeWords({ ...partial, returned: null }),
        'Its changed files and outputs: return not confirmed');
});

test('a folder its collector could not list in full is said as that folder, never one file to fetch', () => {
    const files = [{ path: './', bytes: null, reason: 'listing stopped at its limit' }, { path: 'out/cache/', bytes: null, reason: 'too many files' },
        { path: 'report.md', bytes: 2048, reason: 'too large' }];
    const rows = new Map(sessionRows({ ...SESSION, files_waiting: files }, { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 }));
    assert.match(rows.get('Files'), /\.\/<\/span> · a folder not listed in full · listing stopped at its limit/);
    assert.match(rows.get('Files'), /out\/cache\/<\/span> · a folder not listed in full · too many files/);
    assert.doesNotMatch(rows.get('Files'), /cache\/<\/span> · size unknown/, 'a folder is never one file of unknown size');
    assert.match(rows.get('Files'), /report\.md<\/span> · 2 KB · too large/);
    assert.equal(rows.get('Still to come'),
        'Its changed files and outputs, when it ends; 1 file and 2 folders not listed in full still on build-box (below)');
    assert.equal(stillToComeWords({ ...SESSION, ended: 'completed' }, files.slice(0, 1), 'build-box'),
        '1 folder not listed in full still on build-box (below)');
});

test('a copy whose list of changed files never came back says how its return ended, never a count or a time', () => {
    const released = { state: 'unlisted', outcome: 'released', changed_files: null, evidence_files: null, ignored: 0, at: null };
    const ended = { ...SESSION, ended: 'completed', state: 'terminal', files_waiting: [] };
    assert.equal(stillToComeWords({ ...ended, returned: released }, [], 'build-box'),
        'Nothing; its list of changed files never came back, and you let its files go');
    assert.equal(stillToComeWords({ ...ended, returned: { ...released, outcome: 'unavailable' } }, [], 'build-box'),
        'Nothing; its list of changed files never came back, and build-box no longer held it, so its files could not be fetched');
    assert.equal(stillToComeWords({ ...ended, returned: { ...released, outcome: 'ended' } }, [], 'build-box'),
        'Nothing; its run ended without success and made no list of changed files', 'a failed or cancelled run: no wait');
    const rows = sessionRows({ computer: 'vps', returned: released, deliveryOnly: true }, { computers: computersOf(STATE) });
    assert.equal(rows[1][0], 'Returned');
    assert.equal(rows[1][1], 'Its list of changed files never came back, and you let its files go');
    assert.doesNotMatch(rows[1][1], /came back at|time unknown|0 changed|its changes/, 'no delivery is said');
});

test('two sessions on one card keep their own facts; each row names the computer its recorded run names; history stays', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const runs = ['run-a', 'run-b', 'run-here', 'run-unknown'];
    const record = cardWithRuns(page, runs);
    const first = { ...SESSION, invocation_id: 'inv-a', run_id: 'run-a', unreachable_since: at(18, 38), files_waiting: [] };
    const second = { ...SESSION, invocation_id: 'inv-b', run_id: 'run-b', policy: 'finish_until', finish_until: at(23, 30),
        ends_at: at(23, 30), files_waiting: [] };
    const places = [{ run_id: 'run-a', computer: 'vps' }, { run_id: 'run-b', computer: 'vps' },
        { run_id: 'run-here', computer: 'local' }, { run_id: 'run-unknown', computer: '' }];
    const asked = [];
    let sessions = [first, second];
    const api = { engineConnections: async ({ runs: ids = [] } = {}) => { asked.push([...ids]);
        return { connections: [], sessions, panic: [], places: places.filter((place) => ids.includes(place.run_id)) }; },
    engineConnectionCheck: async () => ({ ok: true }) };
    let remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    try {
        remote.update();
        await settle();
        assert.deepEqual(asked[0], runs, 'the card\'s runs are asked by id');
        const blocks = (card) => card.root.querySelectorAll('.remote-session-facts');
        assert.deepEqual(blocks(record).map((block) => block.dataset.remoteSession), ['inv-a', 'inv-b'], 'one block per session');
        assert.equal(blocks(record)[0].querySelector('[data-remote-invocation]').dataset.remoteInvocation, 'inv-a');
        assert.equal(blocks(record)[0].querySelector('[data-remote-policy="stop"]').getAttribute('aria-checked'), 'true');
        assert.equal(blocks(record)[1].querySelector('[data-remote-policy="finish_until"]').getAttribute('aria-checked'), 'true',
            'each block its own policy');
        assert.deepEqual(record.footEl.querySelectorAll('.remote-session-line').map((line) => line.dataset.remoteSession), ['inv-a']);
        assert.match(markOf(record.root, 'run-a').textContent, /build-box/);
        assert.match(markOf(record.root, 'run-here').textContent, /This computer/, 'This computer only where its recorded run says so');
        assert.equal(markOf(record.root, 'run-unknown'), null, 'an unknown run names no computer');
        // The second one ends with everything home: it stays on its card as history, with no choice to offer.
        const home = { state: 'applied', changed_files: 2, ignored: 0, evidence_files: 0, at: at(19, 5) };
        sessions = [first, { ...second, ended: 'completed', state: 'terminal', deadline_state: 'closed', returned: home }];
        Object.assign(places[1], { invocation_id: second.invocation_id, returned: home });  // its own addressed record says what came back
        await page.fire('click', { target: record.footEl.querySelector('[data-remote-check]') });
        await settle();
        assert.deepEqual(asked[1], ['run-a', 'run-b', 'run-unknown'], 'a run on this computer is not asked again');
        const ended = blocks(record)[1];
        assert.match(ended.textContent, /ended there/);
        assert.match(ended.textContent, /came back at 19:05: 2 changed files/);
        assert.equal(ended.querySelector('[data-remote-policy]'), null);
        // Opened again: both sessions and their ordinary controls are there at once, before any read.
        remote.destroy();
        const again = cardWithRuns(page, runs);
        remote = createRemoteSessions({ page, records: new Map([['card', again]]), latest: () => STATE, api, win: null });
        remote.update();
        assert.deepEqual(blocks(again).map((block) => block.dataset.remoteSession), ['inv-a', 'inv-b']);
        assert.ok(again.footEl.querySelector('[data-remote-check="vps"]'), 'its Check status is there');
        assert.ok(again.root.querySelector('[data-remote-policy="stop"]'));
    } finally { remote.destroy(); }
});

test('a removed computer\'s session keeps its history: its run is asked once by id though no computer is saved', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-gone', 'run-here']);
    const gone = { ...SESSION, invocation_id: 'inv-gone', run_id: 'run-gone', computer: 'old-box', ended: 'cancelled', state: 'terminal',
        returned: { state: 'applied', changed_files: 1, ignored: 0, evidence_files: 0, at: at(19, 5) }, files_waiting: [] };
    const asked = [];
    const api = { engineConnections: async ({ runs: ids = [] } = {}) => { asked.push([...ids]); return { connections: [], sessions: [gone],
        panic: [], places: [{ run_id: 'run-gone', computer: 'old-box' }, { run_id: 'run-here', computer: 'local' }] }; } };
    const none = { computers: { ...STATE.computers, engines: [] } };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => none, api, win: null });
    try {
        remote.update();
        await settle();
        assert.deepEqual(asked, [['run-gone', 'run-here']]);
        assert.match(record.root.querySelector('.remote-session-facts').textContent, /cancelled there/);
        assert.match(markOf(record.root, 'run-gone').textContent, /old-box/, 'named as its record says');
        remote.update();
        await settle();
        assert.equal(asked.length, 1, 'an answered run is not asked again while no computer is saved');
    } finally { remote.destroy(); }
});

test('two foot lines update in place: one that goes takes nothing of the other, whose controls stay', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-a', 'run-b']);
    const silent = (id) => ({ ...SESSION, invocation_id: `inv-${id}`, run_id: `run-${id}`, unreachable_since: at(18, 38), files_waiting: [] });
    let sessions = [silent('a'), silent('b')];
    const api = { engineConnections: async () => ({ connections: [], sessions, panic: [], places: [] }),
        engineConnectionCheck: async () => ({ ok: true }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    const lines = () => record.footEl.querySelectorAll('.remote-session-line');
    try {
        remote.update();
        await settle();
        assert.deepEqual(lines().map((line) => line.dataset.remoteSession), ['inv-a', 'inv-b']);
        sessions = [{ ...silent('a'), unreachable_since: null }, silent('b')];  // the first answers again
        await page.fire('click', { target: lines()[0].querySelector('[data-remote-check]') });
        await settle();
        assert.deepEqual(lines().map((line) => line.dataset.remoteSession), ['inv-b']);
        assert.ok(lines()[0].querySelector('[data-remote-check="vps"]'), 'the remaining line keeps its Check status');
        sessions = [silent('a'), silent('b')];  // it goes silent again: back before the other, never beside a gone node
        await page.fire('click', { target: lines()[0].querySelector('[data-remote-check]') });
        await settle();
        assert.deepEqual(lines().map((line) => line.dataset.remoteSession), ['inv-a', 'inv-b']);
        assert.equal(record.root.querySelectorAll('.remote-session-facts').length, 2);
    } finally { remote.destroy(); }
});

test('a press says Applying… while it waits, then its own outcome; no answer at all is unknown, never "not applied"', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    let pending;
    const api = { engineConnections: async () => ({ connections: [], sessions: [{ ...SESSION, files_waiting: [] }], panic: [], places: [] }),
        remoteSessionPermission: () => new Promise((resolve, reject) => { pending = { resolve, reject }; }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    const result = () => record.root.querySelector('[data-remote-result]').textContent;
    const press = () => page.fire('click', { target: record.root.querySelector('[data-remote-policy="finish_until"]') });
    try {
        remote.update();
        await settle();
        await press();
        assert.equal(result(), 'Applying…');
        assert.equal(record.root.querySelector('[data-remote-policy="finish_until"]').getAttribute('aria-busy'), 'true');
        pending.resolve({ outcome: 'unconfirmed', code: 'daemon_unreachable' });
        await settle();
        assert.equal(result(), 'Sent, not confirmed: its answer did not come; the next read says whether it applies (daemon_unreachable).');
        assert.equal(record.root.querySelector('[data-remote-policy="stop"]').getAttribute('aria-checked'), 'true',
            'the choice shown stays the one the engine confirmed');
        await press();
        pending.reject(new TypeError('Failed to fetch'));  // this Mac's request got no answer: it may have been applied
        await settle();
        assert.equal(result(), 'Not confirmed: its answer did not come (Failed to fetch); the next read says what holds there.');
        await press();
        pending.reject(Object.assign(new Error('its stop was asked'), { status: 409 }));
        await settle();
        assert.equal(result(), 'Not applied: its stop was asked');
    } finally { remote.destroy(); }
});

test('a held remote permission press cannot acquire a new cutoff or invocation', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    const win = env.window;
    let now = at(19, 0) * 1000 - 1000;
    t.mock.method(Date, 'now', () => now);
    let session = { ...SESSION, files_waiting: [] };
    const calls = [];
    const api = { engineConnections: async () => ({ sessions: [session] }),
        remoteSessionPermission: async (id, body) => { calls.push([id, body]); return {}; } };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win });
    t.after(() => remote.destroy());
    const finish = () => record.root.querySelector('[data-remote-policy="finish_until"]');
    const pointer = type => page.fire(type, { target: finish(), button: 0, pointerId: 7, pointerType: 'touch', isPrimary: true });
    const click = (detail = 1) => page.fire('click', { target: finish(), detail, pointerId: 7 });
    const release = async () => { await pointer('pointerup'); await click(); };
    const reword = () => win.dispatchEvent({ type: 'ouro:language-changed' });

    remote.update(); await settle();
    const first = finish();
    first.focus();
    assert.equal(Number(first.dataset.until), at(21, 0));
    await pointer('pointerdown');
    now += 2000;  // same button, but the next whole half hour is now 21:30
    reword();
    assert.equal(finish(), first);
    assert.equal(env.document.activeElement, first);
    assert.equal(first.disabled, false);
    assert.equal(Number(first.dataset.until), at(21, 30));
    await release();
    assert.deepEqual(calls, [], 'the old gesture must not authorize the later offer');

    await pointer('pointerdown');
    reword();  // a repaint with the same offer preserves native activation
    await release(); await settle();
    assert.deepEqual(calls, [['inv-1', { policy: 'finish_until', finish_until: at(21, 30) }]]);
    calls.length = 0;

    await pointer('pointerdown');
    session = { ...session, invocation_id: 'inv-2' };  // the next read binds the same run ID to a new session
    now += 2001;
    remote.update(); await settle();
    assert.notEqual(finish(), first);
    assert.equal(finish().closest('[data-remote-invocation]').dataset.remoteInvocation, 'inv-2');
    await release();
    assert.deepEqual(calls, [], 'an adjusted late click must not authorize the replacement session');

    // Space has separate down and up, while assistive activation need not have a pointer event at all.
    await page.fire('keydown', { target: finish(), key: ' ' });
    now = at(19, 30) * 1000 + 1000;
    reword();
    await click(0);
    assert.deepEqual(calls, [], 'a held Space must not authorize a different cutoff either');
    await click(0);
    assert.deepEqual(calls, [['inv-2', { policy: 'finish_until', finish_until: at(22, 0) }]]);
    await settle();
});

test('remote repaint keeps mounted controls and holds one release from confirmation through readback', async (t) => {
    const { applyPayload, currentPayload, pendingMisses } = await import('../modules/i18n.js');
    const previous = currentPayload();
    const env = setup(t);
    const { page, note } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    const records = new Map([['card', record]]);
    const silent = { ...SESSION, unreachable_since: at(18, 38) };
    let reads = 0, asks = 0, confirm, completeRelease, completeRead;
    const releases = [];
    const api = {
        engineConnections: () => ++reads === 1 ? Promise.resolve({ sessions: [silent] })
            : new Promise(resolve => { completeRead = resolve; }),
        remoteSessionReleaseCopy: (id) => { releases.push(id); return new Promise(resolve => { completeRelease = resolve; }); },
    };
    const win = env.window;
    const remote = createRemoteSessions({ page, records, latest: () => STATE, api, win,
        ask: () => { asks += 1; return new Promise(resolve => { confirm = resolve; }); } });
    const policy = () => record.root.querySelector('[data-remote-policy="finish_until"]');
    const release = () => record.root.querySelector('[data-remote-release]');
    const check = () => note.querySelector('[data-remote-check]');
    const clickRelease = () => page.fire('click', { target: release() });
    const reword = (payload) => {
        // Exercise the event handler without the unrelated document-wide overlay.
        delete globalThis.document;
        try { applyPayload(payload); } finally { globalThis.document = env.document; }
        win.dispatchEvent({ type: 'ouro:language-changed' });
    };
    try {
        remote.update(); await settle();
        const [firstPolicy, firstRelease, firstCheck] = [policy(), release(), check()];
        firstRelease.focus();
        reword({ language: 'fr', entries: {
            'Let them go': { text: 'Supprimer la copie' }, 'Check': { text: 'Vérifier' },
            'Finish on its own until {time}': { text: 'Laisser finir avant {time}' },
        } });
        assert.equal(pendingMisses().length, 0, 'saying the existing view again is passive');
        assert.equal(env.document.activeElement, firstRelease);
        assert.equal(policy(), firstPolicy);
        assert.equal(check(), firstCheck);
        assert.equal(release(), firstRelease);
        assert.equal(firstRelease.textContent, 'Supprimer la copie');
        assert.match(firstPolicy.textContent, /^Laisser finir avant /);
        assert.equal(firstCheck.textContent, 'Vérifier');
        assert.equal(reads, 1, 'a dictionary change only repaints');
        await clickRelease();
        remote.update();
        assert.equal(release().disabled, true);
        await clickRelease();
        assert.equal(asks, 1);
        confirm(false);
        await settle();
        assert.equal(release(), firstRelease);
        assert.equal(release().disabled, false, 'cancelling settles the action without sending');
        assert.deepEqual(releases, []);

        await clickRelease();
        confirm(true);
        await settle();
        const remounted = cardWithRuns(page, ['run-9']);
        records.set('second', remounted);
        remote.update();
        const secondRelease = remounted.root.querySelector('[data-remote-release]');
        assert.ok(secondRelease && secondRelease !== firstRelease);
        assert.equal(secondRelease.disabled, true);
        await page.fire('click', { target: secondRelease });
        completeRelease({ released: 1 });
        await settle();
        assert.equal(reads, 2);
        assert.equal(secondRelease.disabled, true, 'keep the hold until current custody is read');
        assert.deepEqual(releases, ['inv-1']);
        completeRead({ sessions: [{ ...silent, files_waiting: [] }] });
        await settle();
        assert.equal(release(), null);
        assert.equal(remounted.root.querySelector('[data-remote-release]'), null);
    } finally {
        remote.destroy();
        reword(previous);
    }
    assert.equal(win.events.get('ouro:language-changed').length, 0);
});

test('this page\'s Panic is said at once, never behind a read a lost connection holds', async (t) => {
    const env = setup(t);
    const { page, note } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    let reads = 0;
    const listing = { connections: [], sessions: [{ ...SESSION, files_waiting: [{ path: 'build.log', bytes: 48_000, reason: 'too large' }] }],
        panic: [{ computer: 'vps', unconfirmed: 1, finishing: 0, latest_end: at(18, 53), ends_unknown: 0 }],
        places: [{ run_id: 'run-9', computer: 'vps' }] };
    const restored = { ...SESSION, invocation_id: 'inv-restored', run_id: 'run-restored', files_waiting: [] };
    const after = { ...listing, sessions: [...listing.sessions, restored],
        connections: [{ name: 'vps', owed_stops: { runs: 1, starts: 0 } }],
        panic: [{ ...listing.panic[0], unconfirmed: 2 }] };
    const pressed = [];
    const api = { engineConnections: () => { reads += 1; return reads === 2 ? new Promise(() => {}) : Promise.resolve(reads === 1 ? listing : after); },
        remoteSessionReleaseCopy: async () => ({ released: 1 }),
        remoteSessionPermission: async (id) => { pressed.push(id); return { view: { policy: 'finish_until' } }; } };
    const win = new NodeStub('window');
    const records = new Map([['card', record]]);
    const remote = createRemoteSessions({ page, records, latest: () => STATE, api, win, ask: async ({ body }) => {
        assert.match(body, /were not copied back will be lost/);
        return true;
    } });
    try {
        remote.update();
        await settle();
        assert.equal(record.footEl.querySelector('.remote-session-line'), null, 'a session that answers needs no line');
        await page.fire('click', { target: record.root.querySelector('[data-remote-release]') });  // its read never answers
        await settle();
        assert.equal(reads, 2);
        win.dispatchEvent({ type: 'ouro:panic' });
        assert.match(record.footEl.querySelector('.remote-session-line').textContent, /Stop asked, not confirmed/);
        assert.match(note.textContent, /1 session on build-box: stop asked, not confirmed; the last stops no later than 18:53:00/);
        assert.equal(record.root.querySelector('[data-remote-policy="finish_until"]').disabled, true, 'nothing lengthens it now');
        const newCard = cardWithRuns(page, [restored.run_id]);
        records.set('restored', newCard);
        remote.update();
        await new Promise((resolve) => setTimeout(resolve, 1600));
        assert.equal(reads, 3, 'the read after Panic does not wait behind the one that never answered');
        assert.match(note.textContent, /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.doesNotMatch(note.textContent, /2 sessions/);
        assert.equal(record.root.querySelector('[data-remote-policy="finish_until"]').disabled, true);
        assert.equal(newCard.footEl.querySelector('.remote-session-line'), null);
        const finish = newCard.root.querySelector('[data-remote-policy="finish_until"]');
        assert.ok(finish && !finish.disabled);
        await page.fire('click', { target: finish });
        await settle();
        assert.deepEqual(pressed, ['inv-restored'], 'the new session has its own working controls');
    } finally { remote.destroy(); }
});

test('older visible runs get a turn even when newer cards remain eligible', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const ids = Array.from({ length: 129 }, (_, i) => `run-visible-${i}`);
    const record = cardWithRuns(page, ['run-9', ...ids]);
    const asked = [];
    const api = { engineConnections: async ({ runs }) => { asked.push(runs); return { connections: [], places: [], panic: [],
        sessions: [{ ...SESSION, unreachable_since: at(18, 38), files_waiting: [] }] }; },
    engineConnectionCheck: async () => ({ ok: true }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    try {
        remote.update();
        await settle();
        for (let i = 0; i < 2; i += 1) {
            await page.fire('click', { target: record.footEl.querySelector('[data-remote-check]') });
            await settle();
        }
        assert.equal(asked.length, 3);
        assert.ok(asked.every((batch) => batch.length <= 64));
        assert.equal(new Set(asked.flat()).size, 130, 'all eligible visible runs were asked across three bounded reads');
    } finally { remote.destroy(); }
});

test('a neighbouring batch cannot replace the requested file fact with a stale live row', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const ids = Array.from({ length: 126 }, (_, i) => `run-peer-${i}`);
    const record = cardWithRuns(page, ['run-9', 'run-live', ...ids]);  // 128 runs: reads 1 and 3 leave the first two out
    const asked = [];
    const ended = { ...SESSION, ended: 'completed', state: 'terminal',
        files_waiting: [{ path: 'more.txt', bytes: 1, reason: 'no room on this computer' }] };
    const running = { ...SESSION, invocation_id: 'inv-live', run_id: 'run-live', files_waiting: [] };
    const delivered = { state: 'no_changes', changed_files: 0, ignored: 2, evidence_files: 1, at: null };
    const stale = { ...delivered, ignored: 1, at: at(18, 0) };
    const own = (session, returned) => ({ run_id: session.run_id, invocation_id: session.invocation_id, computer: session.computer, returned });
    const api = {
        engineConnections: async ({ runs }) => {
            asked.push(runs);
            const addressed = runs.includes(ended.run_id);
            return { connections: [], panic: [], places: addressed ? [own(ended, delivered), own(running, null)] : [],
                sessions: addressed ? [{ ...ended, returned: delivered }, running]
                    : [{ ...ended, returned: stale }, { ...running, returned: stale }] };
        },
        remoteSessionReleaseCopy: async () => ({ released: 0 }),
    };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null,
        ask: async () => true });
    const block = (key) => record.root.querySelectorAll('.remote-session-facts').find((node) => node.dataset.remoteSession === key);
    const toCome = (key) => block(key).querySelectorAll('.chat-live-fact')
        .find((row) => row.children[0].textContent === 'Still to come').children[1].textContent;
    const release = () => block('inv-1').querySelector('[data-remote-release]');
    const letGo = async () => { await page.fire('click', { target: release() }); await settle(); };
    const verified = '1 file still on build-box (below); came back (time unknown): 0 changed files, 2 outputs, 1 evidence file';
    try {
        remote.update();
        await settle();
        // Listed, not yet read by id: the waiting file and the controls are said; whether files came back is not known.
        assert.ok(!asked[0].includes(ended.run_id) && !asked[0].includes(running.run_id));
        assert.equal(toCome('inv-1'), 'File return not confirmed yet; 1 file still on build-box (below)');
        assert.equal(toCome('inv-live'), 'File return not confirmed yet');
        assert.ok(release());
        assert.equal(block('inv-live').querySelector('[data-remote-policy="stop"]').getAttribute('aria-checked'), 'true');
        await letGo();  // read 2 asks both by id
        assert.ok(asked[1].includes(ended.run_id) && asked[1].includes(running.run_id));
        assert.equal(toCome('inv-1'), verified);
        assert.equal(toCome('inv-live'), 'Its changed files and outputs, when it ends', 'its own record has no receipt');
        await letGo();  // read 3 asks neither and lists the stale rows again
        assert.equal(asked.length, 3);
        assert.ok(asked.every((batch) => batch.length === 64));
        assert.ok(!asked[2].includes(ended.run_id) && !asked[2].includes(running.run_id));
        assert.equal(toCome('inv-1'), verified);
        assert.equal(toCome('inv-live'), 'Its changed files and outputs, when it ends');
    } finally { remote.destroy(); }
});

test('an addressed return with no bound permission has no session controls', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    const api = { engineConnections: async () => ({ sessions: [], places: [{ run_id: 'run-9',
        invocation_id: SESSION.invocation_id, computer: SESSION.computer,
        returned: { state: 'no_changes', changed_files: 0, ignored: 1, evidence_files: 1, at: null } }] }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    try {
        remote.update();
        await settle();
        const facts = record.root.querySelector('.remote-session-facts');
        assert.match(facts.textContent, /session permission not confirmed/);
        assert.match(facts.textContent, /time unknown.*1 output, 1 evidence file/);
        assert.equal(facts.querySelector('[data-remote-policy]'), null);
        assert.equal(facts.querySelector('[data-remote-release]'), null);
        assert.equal(record.footEl.querySelector('.remote-session-line'), null);
    } finally { remote.destroy(); }
});

test('a reloaded room counts only the stops Panic still owes, with no time borrowed from other sessions there', async (t) => {
    const env = setup(t);
    const { page, note } = roomPage(env);
    const listing = { sessions: [{ ...SESSION, invocation_id: 'inv-lab', run_id: 'run-lab', computer: 'lab', stop_owed: true, files_waiting: [] }],
        connections: [{ name: 'vps', observation: { state: 'offline' }, owed_stops: { runs: 0, starts: 1 } },
            { name: 'lab', observation: { state: 'connected' }, owed_stops: { runs: 0, starts: 0 } }],
        panic: [{ computer: 'vps', unconfirmed: 10, finishing: 0, latest_end: at(18, 53), ends_unknown: 0 },
            { computer: 'lab', unconfirmed: 1, finishing: 0, latest_end: at(18, 53), ends_unknown: 0 }], places: [] };
    const remote = createRemoteSessions({ page, records: new Map(), latest: () => STATE, api: { engineConnections: async () => listing }, win: null });
    try {
        remote.update();
        await settle();
        assert.match(note.textContent, /1 stop on build-box asked by Emergency Stop, not confirmed/, 'a start without a run id keeps its owed stop');
        assert.doesNotMatch(note.textContent, /10 sessions|18:53|lab-gpu/, 'neither the other nine, their time, nor a stop only its permission marker records');
    } finally { remote.destroy(); }
});

test('two sessions under one run id from different engines are said as that, never one\'s policy or controls for the other', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-7']);
    const here = { ...SESSION, invocation_id: 'inv-here', run_id: 'run-7', files_waiting: [] };
    const there = { ...SESSION, invocation_id: 'inv-there', run_id: 'run-7', computer: 'lab', policy: 'finish_until',
        finish_until: at(23, 30), unreachable_since: at(18, 38), files_waiting: [] };
    const api = { engineConnections: async () => ({ connections: [], sessions: [here, there], panic: [], places: [] }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    try {
        remote.update();
        await settle();
        const [block, ...more] = record.root.querySelectorAll('.remote-session-facts');
        assert.equal(more.length, 0);
        assert.equal(block.dataset.remoteSession, 'ambiguous:run-7');
        assert.match(block.textContent, /more than one session there carries this run id, so this computer cannot tell which is this one/);
        assert.equal(block.querySelector('[data-remote-policy]'), null, 'no policy of either');
        assert.equal(record.footEl.querySelector('.remote-session-line'), null, 'nor a line or a control');
    } finally { remote.destroy(); }
});

/* ---- The page's one read: one timer while a room is mounted; only a complete answer changes what is said ---------- */

// A page with rooms and a listing the scene answers as it says: `reply(kind)` sets what the next reads get: 'clean'
// (complete, nothing owed), 'owed' (complete, one run-id-less start owed on a removed computer, and the card's session
// unreachable), 'fail' (the read throws), 'malformed' (members missing), 'unread' (the stop ledger was not read);
// `hold()` keeps the next read open until `release()`.
function pollStand(t) {
    const env = setup(t);
    const armed = new Map();
    let serial = 0;
    const realSet = globalThis.setInterval, realClear = globalThis.clearInterval;
    globalThis.setInterval = (fn, ms) => { const id = ++serial; if (ms === 30_000) armed.set(id, fn); return id; };
    globalThis.clearInterval = (id) => { armed.delete(id); };
    t.after(() => { globalThis.setInterval = realSet; globalThis.clearInterval = realClear; });
    let kind = 'clean', held = null, reads = 0;
    const session = (silent) => ({ ...SESSION, files_waiting: [], unreachable_since: silent ? at(18, 38) : null });
    const body = (owed) => ({ stop_ledger_read: true, places: [], panic: [], this_computer: 'MacBook Pro',
        sessions: [session(owed)],
        connections: owed ? [{ name: 'gone', label: 'gone', removed: true, observation: { state: 'removed' }, owed_stops: { runs: 0, starts: 1 } }] : [] });
    const answer = (now) => {
        if (now === 'fail') throw new Error('offline');
        if (now === 'malformed') return { sessions: [], connections: [] };
        if (now === 'unread') return { ...body(false), stop_ledger_read: false };
        if (now === 'none') return { ...body(false), sessions: [] };  // nothing anywhere
        if (now === 'nostarts') {  // HTTP 200, the owed start's `starts` deleted: not a zero, an incomplete answer
            const short = body(true);
            delete short.connections[0].owed_stops.starts;
            return short;
        }
        if (now === 'nullcounts') return { ...body(true), connections: [{ ...body(true).connections[0], owed_stops: null }] };
        if (now === 'noname') { const short = body(false); delete short.this_computer; return short; }  // nothing owed, but short
        if (now === 'badname') return { ...body(false), this_computer: 7 };
        return body(now === 'owed');
    };
    const named = (now, name) => { const reply = answer(now); if (name) reply.this_computer = name; return reply; };
    const api = { raw: true, engineConnections: () => {
        reads += 1;
        const now = kind, name = stand.name;
        if (held) { const gate = held; held = null; return gate.promise.then(() => named(now, name)); }
        return Promise.resolve().then(() => named(now, name));
    } };
    const rooms = [];
    const stand = {
        win: new EventTarget(),  // the page's window: Panic is said on it (ouro:panic)
        state: STATE,
        get reads() { return reads; },
        get timers() { return armed.size; },
        reply(next) { kind = next; },
        hold() { let release; held = { promise: new Promise((resolve) => { release = resolve; }) }; stand.release = release; },
        room() {
            const { page, note } = roomPage(env);
            const card = cardWithRuns(page, ['run-9']);
            const view = createRemoteSessions({ page, records: new Map([['card', card]]), latest: () => stand.state, api, win: stand.win });
            rooms.push(view);
            view.update();
            return { view, page, line: () => note.textContent, card: () => card.root.textContent };
        },
        async tick() { for (const fn of [...armed.values()]) fn(); await settle(); await settle(); },
        settle: async () => { await settle(); await settle(); },
        close() { for (const view of rooms.splice(0)) view.destroy(); },
    };
    t.after(() => stand.close());
    return stand;
}
const OWED_LINE = /1 stop on gone asked by Emergency Stop, not confirmed/;
const SILENT = /No answer since 18:38/;

test('every room of a page shares one half-minute read while a room is mounted; the last room closed releases it', async (t) => {
    const s = pollStand(t);
    const rooms = Array.from({ length: 20 }, () => s.room());
    await s.settle();
    assert.equal(s.timers, 1, 'twenty rooms, one timer');
    for (const room of rooms.slice(1)) room.view.destroy();
    assert.equal(s.timers, 1, 'a room still mounted keeps it');
    rooms[0].view.destroy();
    assert.equal(s.timers, 0, 'the last room closed releases it');
});

test('an install with no remote computer keeps one timer and one request per tick: the accepted cost of never hiding a stop', async (t) => {
    const s = pollStand(t);
    s.state = { computers: { ...STATE.computers, engines: [] } };
    s.reply('none');
    s.room();
    await s.settle();
    const before = s.reads;
    assert.equal(s.timers, 1);
    await s.tick();
    await s.tick();
    assert.equal(s.reads - before, 2, 'one request per tick, nothing more');
    assert.equal(s.timers, 1, 'never retired');
});

for (const failure of ['fail', 'malformed', 'unread']) {
    test(`a ${failure} answer leaves the known lines and the card's facts as they were; the next complete one updates them`, async (t) => {
        const s = pollStand(t);
        s.reply('owed');
        const main = s.room();
        await s.settle();
        assert.match(main.line(), OWED_LINE);
        assert.match(main.card(), SILENT);
        s.reply(failure);
        await s.tick();
        await s.tick();
        assert.match(main.line(), OWED_LINE, 'the owed stop is still said');
        assert.match(main.card(), SILENT, 'and the card still says its session is silent');
        assert.equal(s.timers, 1);
        s.reply('clean');
        await s.tick();
        assert.doesNotMatch(main.line(), OWED_LINE, 'a complete answer that clears the debt removes its line');
        assert.doesNotMatch(main.card(), SILENT, 'and updates the card');
    });
}

test('Emergency Stop pressed during a read in flight keeps the known line through a failed follow-up', async (t) => {
    const s = pollStand(t);
    s.reply('owed');
    const main = s.room();
    await s.settle();
    assert.match(main.line(), OWED_LINE);
    s.hold();
    const flight = s.tick();  // a read on its way
    s.win.dispatchEvent(new Event('ouro:panic'));
    assert.match(main.line(), OWED_LINE, 'the pending stop adds to what is owed, never in its place');
    s.reply('fail');
    s.release();
    await flight;
    await new Promise((resolve) => setTimeout(resolve, 1600));  // Panic's own follow-up read, 1.5 s later: it fails
    await s.settle();
    assert.match(main.line(), OWED_LINE, 'a failed follow-up changes nothing');
});

test('a late answer to an older read never replaces a newer complete one', async (t) => {
    const s = pollStand(t);
    s.reply('owed');
    const main = s.room();
    await s.settle();
    s.hold();
    const older = s.tick();  // asked first, answered last: it will say the stop is still owed
    s.reply('clean');
    s.win.dispatchEvent(new Event('ouro:panic'));  // Panic reads anew past the read in flight, 1.5 s later
    await new Promise((resolve) => setTimeout(resolve, 1600));
    await s.settle();
    assert.doesNotMatch(main.line(), OWED_LINE, 'the newer complete answer cleared the debt');
    s.reply('owed');
    s.release();
    await older;
    await s.settle();
    assert.doesNotMatch(main.line(), OWED_LINE, 'the older answer is not adopted over it');
});

test('a room that mounts says at once what the page already knows', async (t) => {
    const s = pollStand(t);
    s.reply('owed');
    s.room();
    await s.settle();
    s.reply('fail');  // nothing new can be read now
    const second = s.room();
    assert.match(second.line(), OWED_LINE, 'the known owed stop, before any read of its own');
});

test('an owed row short of a count, a 503 and an unread ledger leave the known owed line; the next complete answer updates it', async (t) => {
    const s = pollStand(t);
    s.reply('owed');
    const main = s.room();
    await s.settle();
    assert.match(main.line(), OWED_LINE);
    for (const bad of ['nostarts', 'nullcounts', 'noname', 'badname', 'fail', 'unread']) {
        s.reply(bad);
        await s.tick();
        assert.match(main.line(), OWED_LINE, `${bad}: the owed stop is still said, never counted as zero`);
    }
    s.reply('clean');
    await s.tick();
    assert.doesNotMatch(main.line(), OWED_LINE, 'a complete answer settles it');
});

test('a visible run on a computer removed during its stop is still asked by id until an addressed answer settles it', async (t) => {
    const env = setup(t);
    const ticks = [];
    const realSet = globalThis.setInterval, realClear = globalThis.clearInterval;
    globalThis.setInterval = (fn, ms) => { if (ms === 30_000) ticks.push(fn); return ticks.length; };
    globalThis.clearInterval = () => {};
    t.after(() => { globalThis.setInterval = realSet; globalThis.clearInterval = realClear; });
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    const asked = [];
    let state = STATE, settled = false;
    const pending = { ...SESSION, files_waiting: [], stop_owed: true };
    const ended = { ...SESSION, files_waiting: [], state: 'terminal', ended: 'cancelled', stop_owed: false,
        returned: { state: 'applied', changed_files: 0, ignored: 0, evidence_files: 0, at: at(19, 5) } };
    // The host's bulk listing leaves out a terminal run with nothing waiting; only a read by id answers it.
    const api = { engineConnections: async ({ runs = [] } = {}) => {
        asked.push([...runs]);
        const byId = runs.includes('run-9');
        return { sessions: settled ? (byId ? [ended] : []) : [pending],
            places: byId ? [{ run_id: 'run-9', computer: 'vps', invocation_id: 'inv-1', returned: settled ? ended.returned : null }] : [] };
    } };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => state, api, win: null });
    const now = Date.now;
    try {
        remote.update();
        await settle();
        assert.match(record.root.textContent, /Stop asked, not confirmed/);
        state = { computers: { ...STATE.computers, engines: [] } };  // the last computer removed during the stop
        settled = true;  // and the host settles the session meanwhile
        Date.now = () => now() + 31_000;
        remote.update();
        for (const tick of ticks) tick();  // the page's half-minute read
        await settle();
        assert.ok(asked.at(-1).includes('run-9'), 'the unsettled run is asked by id though no computer is saved');
        assert.doesNotMatch(record.root.textContent, /Stop asked, not confirmed/, 'the card no longer says a stop is pending');
        assert.match(record.root.textContent, /cancelled there/);
    } finally { Date.now = now; remote.destroy(); }
});

test('a copy whose list never came back settles once its files are let go: its last receipt is said and its run no longer asked', async (t) => {
    const env = setup(t);
    const ticks = [];
    const realSet = globalThis.setInterval, realClear = globalThis.clearInterval;
    globalThis.setInterval = (fn, ms) => { if (ms === 30_000) ticks.push(fn); return ticks.length; };
    globalThis.clearInterval = () => {};
    t.after(() => { globalThis.setInterval = realSet; globalThis.clearInterval = realClear; });
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    const asked = [];
    let letGo = false;
    const ended = { ...SESSION, state: 'terminal', ended: 'completed',
        files_waiting: [{ path: './', bytes: null, reason: 'its listing did not come home' }] };
    const receipt = { state: 'unlisted', outcome: 'released', changed_files: null, evidence_files: null, ignored: 0, at: null };
    // The host's bulk listing leaves out a terminal run with nothing waiting; only a read by id answers it.
    const api = { engineConnections: async ({ runs = [] } = {}) => {
        asked.push([...runs]);
        const byId = runs.includes('run-9');
        return { sessions: byId ? [letGo ? { ...ended, files_waiting: [] } : ended] : [],
            places: byId ? [{ run_id: 'run-9', computer: 'vps', invocation_id: 'inv-1', returned: letGo ? receipt : null }] : [] };
    } };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    try {
        remote.update();
        await settle();
        const facts = () => record.root.querySelector('.remote-session-facts');
        assert.match(facts().textContent, /1 folder not listed in full still on build-box/);
        assert.ok(facts().querySelector('[data-remote-release]'), 'what waits there can be let go');
        letGo = true;  // the owner let them go; the sweep wrote the copy's last receipt
        for (const tick of ticks) tick();
        await settle();
        assert.ok(asked.at(-1).includes('run-9'), 'asked by id while something of it waited');
        assert.match(facts().textContent, /Nothing; its list of changed files never came back, and you let its files go/);
        assert.equal(facts().querySelector('[data-remote-release]'), null, 'nothing is left to let go');
        const reads = asked.length;
        for (const tick of ticks) tick();
        await settle();
        assert.equal(asked.length, reads + 1, 'the page keeps its one half-minute read');
        assert.ok(!asked.at(-1).includes('run-9'), 'a run its last receipt settled is no longer asked by id');
        assert.match(facts().textContent, /you let its files go/, 'and its card keeps that receipt');
    } finally { remote.destroy(); }
});

test('a page that has read nothing reads at its first room, with no computer saved and no card waiting', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    let reads = 0;
    const api = { engineConnections: async () => { reads += 1; return {}; } };
    const remote = createRemoteSessions({ page, records: new Map(), latest: () => ({ computers: { ...STATE.computers, engines: [] } }), api, win: null });
    try {
        remote.update();
        assert.equal(reads, 1, 'asked at once, not on the first tick');
    } finally { remote.destroy(); }
});

test('this computer\'s name comes only with the newest complete answer', async (t) => {
    const s = pollStand(t);
    s.name = 'Mac A';
    s.reply('clean');
    s.room();
    await s.settle();
    s.name = 'Mac B';
    s.reply('unread');
    await s.tick();
    assert.equal(computersModule.MAC_NAME, 'Mac A', 'a rejected reply names nothing');
    s.name = 'Mac C';
    s.reply('clean');
    s.hold();
    const older = s.tick();
    s.name = 'Mac D';
    s.win.dispatchEvent(new Event('ouro:panic'));
    await new Promise((resolve) => setTimeout(resolve, 1600));
    await s.settle();
    assert.equal(computersModule.MAC_NAME, 'Mac D');
    s.release();
    await older;
    await s.settle();
    assert.equal(computersModule.MAC_NAME, 'Mac D', 'a stale complete reply names nothing over a newer one');
});

test('a mounting room paints the computers\' labels at once; a Panic after the last room closed reads nothing', async (t) => {
    const s = pollStand(t);
    s.state = { computers: { ...STATE.computers, engines: [{ name: 'gone', label: 'old-box', enabled: true, trusted: true }] } };
    s.reply('owed');
    const first = s.room();
    await s.settle();
    s.reply('fail');
    const second = s.room();
    assert.match(second.line(), /on old-box asked by Emergency Stop/, 'its label, not the raw key, from the first paint');
    s.win.dispatchEvent(new Event('ouro:panic'));
    first.view.destroy();
    second.view.destroy();
    const before = s.reads;
    await new Promise((resolve) => setTimeout(resolve, 1600));
    assert.equal(s.reads, before, 'the Panic read waits for no room');
});
