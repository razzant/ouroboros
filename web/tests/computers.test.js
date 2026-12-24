// Where agent sessions run (computers.js) and what a session on another engine says (remote_sessions.js): the engines'
// state, an agent's own Engine, a card's Details and foot line matched by its delegated run, the outage line under the
// bar and the Panic lines — every time conditional, every unconfirmed fact a word beside the ring. A room keeps its model
// and has no placement of its own no "+" section, no capsule switch.
import assert from 'node:assert/strict';
import test from 'node:test';
import * as computersModule from '../modules/computers.js';
import {
    LOCAL, ORDER_SENTENCE, THIS_COMPUTER, adoptThisComputer, agentComputerOptions, computerMarkHtml, computersFromSettings, computersLead,
    computersOf, mainFallbackWords, withAgentComputer,
} from '../modules/computers.js';
import { awayAccountHtml, awayModels, computerFieldHtml } from '../modules/agent_computer_field.js';
import { overlaid } from './helpers/overlay_page.js';
import {
    createRemoteSessions as mountRemoteSessions, fileSizeWords, outageWords, panicLines, sentWords, sessionLine, sessionRows,
    sizeWords, startedByWords, stillToComeWords,
} from '../modules/remote_sessions.js';
import { endWords, hhmm } from '../modules/silent_period.js';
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
const APPLIES_NOW = 'Applies to this running session now.';
const RECORDED_STOP = 'Stop recorded here. An extension already sent can still take effect.';
const PANIC_PRESS = 'Panic pressed; receipt unconfirmed.';
const CONTINUING_COST = /work and charges may continue while the stop is unconfirmed/i;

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
        { chip: 'Stop asked, not confirmed', check: true, text: 'Last confirmed deadline: 18:53. Remote work and charges may continue while the stop is unconfirmed.' });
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

test('Stop names an upper bound when the task ends sooner; an inherited deadline is said as the starting session\'s, unchanged here', () => {
    const bound = at(18, 53);
    const policy = sessionRows({ ...SESSION, period_sec: 4 * 3600, ends_at: bound - 90, bound_at: bound },
        { computers: computersOf(STATE), nowMs: at(18, 23) * 1000 });
    assert.match(policy[0][1], /stops no later than 18:51:30$/, 'the confirmed end a 30 min bound actually promises');
    assert.match(policy[1][1], /aria-checked="true" data-remote-policy="stop">Stop within 4 h</,
        'its own 4 h window is capped by the same bound, so "within" names an upper bound, never a flat "after 4 h"');
    assert.doesNotMatch(policy[1][1], /Stop after 4 h/);
    assert.match(policy[1][1], /data-remote-policy="finish_until"[^>]*\sdisabled[ >]/, 'Finish could reach no further than Stop already promises');
    assert.match(policy[1][1], /This task&#39;s time limit is 18:53\./);

    // Its deadline is the starting session's, which may run far longer than this session's own 15 min: never said as it.
    const inherited = sessionRows({ ...SESSION, deadline_origin: 'inherited', change: { policy: 'finish_until', finish_until: at(21, 0),
        at: at(18, 39), state: 'unconfirmed', code: '' } }, { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 })[1][1];
    assert.match(inherited, /aria-checked="true" data-remote-policy="stop" disabled>Stop at the deadline of the session that started it</);
    assert.match(inherited, /aria-checked="false" data-remote-policy="finish_until" disabled>Finish on its own</,
        'Finish offers no time of its own: nothing pressed here reaches that deadline');
    assert.doesNotMatch(inherited, /Stop (after|within) 15 min<|data-remote-keep|may still take effect|Choosing Stop/);
    assert.equal(inherited.match(/<span class="remote-session-note">([^<]*)<\/span>/)[1], 'Last confirmed deadline: 18:53. '
        + 'Its end is inherited from the session that started it; these choices do not change it.');
    assert.match(inherited, /data-tone="warn">Finish on its own until 21:00, asked at 18:39: not confirmed there\.</,
        'a press its record still holds is said, never as one that may still take effect');
    assert.match(sessionRows({ ...SESSION, deadline_origin: 'inherited', confirmed: false, ends_at: null },
        { computers: computersOf(STATE) })[1][1], /aria-checked="false" data-remote-policy="stop" disabled>/, 'nothing confirmed selects nothing');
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
        '{n} sessions on {where}: Panic receipt unconfirmed': { text: '{where} : réception de Panic non confirmée pour {n} sessions' },
        'latest recorded deadline: {last}': { text: 'dernière échéance relevée : {last}' },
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
        [`${where} : réception de Panic non confirmée pour 2 sessions; dernière échéance relevée : 18:53:00`]);
    assert.equal(stillToComeWords({ deliveryOnly: true, returned: { state: 'unlisted', outcome: 'released' } }), 'Liste absente, fichiers abandonnés');
    assert.equal(stillToComeWords({ ...session, returned: undefined }, [{ path: '' }]), `Retour incertain : sur ${where} : des fichiers inconnus`);
    assert.ok(!pendingMisses().some(key => key.includes('<literal>') || key.includes('18:53')));
});

test('a deadline the engine is enforcing, one that ended the run, one that came before it began, and a state it never named', () => {
    const enforcing = { ...SESSION, deadline_state: 'enforcing' };
    assert.equal(endWords(enforcing, 'build-box'), 'build-box is stopping it: its deadline came');
    assert.deepEqual(sessionLine(enforcing, 'build-box'), { chip: 'Stopping', check: true, text: 'build-box is stopping it: its deadline came' });
    assert.match(sessionRows(enforcing, { computers: computersOf(STATE) })[0][1], /build-box is stopping it: its deadline came$/);
    const stopping = sessionRows({ ...enforcing, change: { policy: 'finish_until', finish_until: at(21, 0), at: at(18, 39), state: 'unconfirmed', code: '' } },
        { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 })[1][1];
    assert.match(stopping, /aria-checked="true" data-remote-policy="stop" disabled>/, 'while its deadline is enforced, nothing is chosen anew');
    assert.match(stopping, /data-remote-policy="finish_until" disabled>Finish on its own</);
    assert.match(stopping, /data-remote-result role="status" aria-live="polite"><\/span>/, 'and no press is said to be able to apply');
    assert.doesNotMatch(stopping, /data-remote-keep|asked at 18:39/);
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
        'build-box unreachable since 18:38 · stop not confirmed, last confirmed deadline for this work: 18:53');
    assert.equal(outageWords({ ...silent, confirmed: false, ends_at: null }, 'build-box'),
        'build-box unreachable since 18:38 · when it stops this work is not confirmed yet');
    assert.equal(outageWords(SESSION, 'build-box'), '', 'a computer that answers has no outage');
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 2, finishing: 1, latest_end: at(23, 30) },
        { computer: 'lab', unconfirmed: 1, finishing: 0, latest_end: null }, { computer: 'idle', unconfirmed: 0, finishing: 0, latest_end: null }],
    (name) => ({ vps: 'build-box' }[name] || name)), ['2 sessions on build-box: Panic receipt unconfirmed; previously allowed to finish on their own: 1; latest recorded deadline: 23:30:00',
        '1 session on lab: Panic receipt unconfirmed']);
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 1, finishing: 0, latest_end: at(18, 53) }], () => 'build-box'),
        ['1 session on build-box: Panic receipt unconfirmed; latest recorded deadline: 18:53:00']);
    assert.deepEqual(panicLines([{ computer: 'vps', unconfirmed: 3, finishing: 2, latest_end: null, ends_unknown: 3 }], () => 'build-box'),
        ['3 sessions on build-box: Panic receipt unconfirmed; previously allowed to finish on their own: 2; when the last stops is not confirmed yet'],
        'the previously observed Finish count and the group\'s unknown last stop are independent');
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
        remoteSessionPermission: async (invocation, body) => { calls.push(['permission', invocation, body]); } };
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
        assert.match(note.textContent, /build-box unreachable since 18:38 · stop not confirmed, last confirmed deadline for this work: 18:53/);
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
        assert.equal(gated.disabled, true, 'a later unversioned listing cannot take back the same session’s owed Stop');
        assert.match(line.textContent, /Stop asked, not confirmed/);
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
        ['2 sessions on build-box: Panic receipt unconfirmed; when the last stops is not confirmed yet']);
    assert.deepEqual(panicLines([{ computer: '', unconfirmed: 1, finishing: 0, latest_end: null, ends_unknown: 1 }], () => ''),
        ['1 session on a computer whose record cannot be read: Panic receipt unconfirmed; when the last stops is not confirmed yet'],
        'a session whose permission cannot be read is counted, never dropped or given a time');
});

test('a page-only Panic and a recorded Stop disclose a prior pending Finish, never a current end', () => {
    const uncertain = { ...SESSION, bound_at: at(20, 45), pending_change: heldFinish(at(18, 39)),
        change: heldStop(at(18, 40), { state: 'not_applied', code: 'revision_conflict' }) };
    for (const recorded of [false, true]) {
        const session = { ...uncertain, stop_requested: recorded, unreachable_since: at(18, 38) };
        const options = { panicked: !recorded, computers: computersOf(STATE), nowMs: at(18, 40) * 1000 };
        const [runsOn, policy] = sessionRows(session, options);
        assert.match(runsOn[1], /deadline not confirmed yet/);
        assert.match(policy[1], /data-remote-policy="finish_until" disabled>Finish on its own</);
        assert.ok(policy[1].includes(recorded ? RECORDED_STOP : PANIC_PRESS));
        assert.match(policy[1], /Stop after 15 min, asked at 18:40: not applied there \(revision_conflict\)/);
        assert.match(policy[1], /Earlier choice: Finish on its own until 21:00, asked at 18:39: not confirmed there yet;/);
        assert.equal(policy[1].includes('if already sent'), recorded);
        const foot = sessionLine(session, 'build-box', options);
        assert.equal(foot.chip, recorded ? 'Stop asked, not confirmed' : 'Panic receipt unconfirmed');
        assert.match(foot.text, CONTINUING_COST);
        assert.match(outageWords(session, 'build-box'), /when it stops this work is not confirmed yet/);
        assert.doesNotMatch([runsOn[1], policy[1], foot.text].join(' '), /18:53|at most|nothing lengthens|data-remote-keep/);
    }
});

test('the card paints a held press, a recorded refusal, and a press waiting for an answer', () => {
    const sent = { policy: 'finish_until', finish_until: at(23, 30), state: 'unconfirmed', code: 'unconfirmed', at: at(18, 40) };
    const rows = sessionRows({ ...SESSION, change: sent }, { computers: computersOf(STATE), nowMs: at(18, 41) * 1000 });
    assert.match(rows[1][1], /aria-checked="true" data-remote-policy="stop" data-remote-keep>/,
        'the choice shown is the one the engine confirmed, and it can keep itself over the press held for the other');
    assert.match(rows[1][1], /data-tone="warn">Finish on its own until 23:30, asked at 18:40: not confirmed there yet; it may still take effect\. To keep Stop after 15 min instead, press it\.</,
        'a held press warns: it may still apply');
    const refused = sessionRows({ ...SESSION, change: { ...sent, state: 'not_applied', code: 'conflict' } }, { computers: computersOf(STATE) })[1][1];
    assert.match(refused, /data-tone="danger">Finish on its own until 23:30, asked at 18:40: not applied there \(conflict\)\.</, 'a refusal changed nothing');
    assert.doesNotMatch(refused, /data-remote-keep|To keep/, 'and nothing waits there to keep a choice from');
    const waiting = sessionRows(SESSION, { computers: computersOf(STATE), asking: true })[1][1];
    assert.match(waiting, /aria-busy="true" disabled/);
    assert.match(waiting, /aria-live="polite">Applying…</);
});

test('the confirmed choice keeps itself over a press held for the other: Stop as it is, Finish with a cutoff that lengthens nothing', () => {
    const row = (extra, options = {}) => sessionRows({ ...SESSION, files_waiting: [], ...extra },
        { computers: computersOf(STATE), nowMs: at(18, 40) * 1000, ...options });
    const finishWaits = { policy: 'finish_until', finish_until: at(21, 0), at: at(18, 39), state: 'unconfirmed', code: 'daemon_unreachable' };
    const stopWaits = { policy: 'stop', finish_until: null, at: at(18, 39), state: 'unconfirmed', code: 'daemon_unreachable' };
    const result = (html) => html.match(/data-remote-result[^>]*>([^<]*)</)[1];
    const finishButton = (html) => html.match(/<button[^>]*data-remote-policy="finish_until"[^>]*>[^<]*</)[0];

    const stopKeeps = row({ change: finishWaits })[1][1];
    assert.match(stopKeeps, /aria-checked="true" data-remote-policy="stop" data-remote-keep>Stop after 15 min</);
    assert.equal(result(stopKeeps), 'Finish on its own until 21:00, asked at 18:39: not confirmed there yet; it may still take effect. '
        + 'To keep Stop after 15 min instead, press it.');
    assert.match(finishButton(stopKeeps), new RegExp(`aria-checked="false" data-remote-policy="finish_until" data-until="${at(21, 0)}">`),
        'the other choice is offered as always');

    // Finish chosen, its saved time sooner than its confirmed end: the saved time.
    const sooner = row({ policy: 'finish_until', finish_until: at(20, 45), ends_at: at(20, 45) + 90, change: stopWaits });
    assert.match(finishButton(sooner[1][1]), new RegExp(`aria-checked="true" data-remote-policy="finish_until" data-until="${at(20, 45)}" `
        + 'data-remote-keep>Finish on its own until 20:46<'), 'its label still says where its engine confirmed it ends');
    assert.equal(result(sooner[1][1]), 'Stop after 15 min, asked at 18:39: not confirmed there yet; it may still take effect. '
        + 'To keep Finish on its own until 20:45:00 instead, press it.');
    assert.match(sooner[0][1], /Last confirmed deadline: 20:46:30$/, 'the confirmed end is an observation while a change is held');

    // A saved time later than its confirmed end: the press asks for no more than that end, in whole seconds, said to the second.
    const later = row({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(20, 46) + 30.75, change: stopWaits })[1][1];
    assert.match(finishButton(later), new RegExp(`data-until="${at(20, 46) + 30}" data-remote-keep>Finish on its own until 20:46<`));
    assert.match(result(later), /To keep Finish on its own until 20:46:30 instead, press it\.$/);

    // No confirmed end: the saved time, shown where the press says it.
    const unknownEnd = row({ policy: 'finish_until', finish_until: at(20, 45), ends_at: null, change: stopWaits })[1][1];
    assert.match(finishButton(unknownEnd), new RegExp(`data-until="${at(20, 45)}" data-remote-keep>Finish on its own<`));
    assert.match(result(unknownEnd), /To keep Finish on its own until 20:45:00 instead, press it\.$/);

    // Its task's limit caps the cutoff too.
    const bounded = row({ policy: 'finish_until', finish_until: at(21, 0), ends_at: null, bound_at: at(20, 30), change: stopWaits })[1][1];
    assert.match(finishButton(bounded), new RegExp(`data-until="${at(20, 30)}" data-remote-keep>`));
    assert.match(result(bounded), /To keep Finish on its own until 20:30:00 instead, press it\.$/);

    const noKeep = {
        'its Stop was asked': row({ change: finishWaits, stop_requested: true }),
        'Panic owes its stop': row({ change: finishWaits, stop_owed: true }),
        'this page pressed Panic': row({ change: finishWaits }, { panicked: true }),
        'its end is inherited': row({ change: finishWaits, deadline_origin: 'inherited' }),
        'its deadline is being enforced': row({ change: finishWaits, deadline_state: 'enforcing' }),
        'a press waits for its answer': row({ change: finishWaits }, { asking: true }),
        'its saved time has passed': row({ policy: 'finish_until', finish_until: at(18, 39), ends_at: at(18, 39), change: stopWaits }),
        'its task limit has passed': row({ policy: 'finish_until', finish_until: at(20, 45), ends_at: null, bound_at: at(18, 39), change: stopWaits }),
        'no time is saved for it': row({ policy: 'finish_until', finish_until: null, ends_at: null, change: stopWaits }),
        'the held press is for the same Finish': row({ policy: 'finish_until', finish_until: at(20, 45), ends_at: null, change: finishWaits }),
        'the held press is for the same Stop': row({ change: stopWaits }),
        'the held press was refused': row({ change: { ...finishWaits, state: 'not_applied', code: 'conflict' } }),
        'whether the held press applied is not known': row({ change: { ...finishWaits, state: 'unknown', code: 'moved' } }),
        'nothing is confirmed': row({ change: finishWaits, confirmed: false, ends_at: null }),
    };
    for (const [why, rows] of Object.entries(noKeep)) {
        assert.doesNotMatch(rows[1][1], /data-remote-keep|To keep/, why);
    }
    for (const why of ['its Stop was asked', 'Panic owes its stop', 'this page pressed Panic', 'its end is inherited', 'its deadline is being enforced']) {
        const html = noKeep[why][1][1];
        assert.equal((html.match(/<button[^>]*data-remote-policy[^>]* disabled>/g) || []).length, 2, why);
        assert.ok(!html.includes(APPLIES_NOW), why);
    }
    assert.ok(stopKeeps.includes(APPLIES_NOW), 'a live choice still applies to this session');
    assert.match(noKeep['this page pressed Panic'][1][1], /Last confirmed deadline: 18:53/);
    assert.match(noKeep['its deadline is being enforced'][1][1], /build-box is stopping it: its deadline came/);
    assert.equal(result(noKeep['its Stop was asked'][1][1]), `${RECORDED_STOP} Finish on its own until 21:00, asked at 18:39: `
        + 'not confirmed there yet; if already sent, it may still take effect.');
    assert.equal(result(noKeep['its end is inherited'][1][1]), 'Finish on its own until 21:00, asked at 18:39: not confirmed there.',
        'the held press is still said where nothing here can keep a choice over it, never as one that may still apply');
    assert.equal(result(noKeep['its deadline is being enforced'][1][1]), '', 'its deadline came: no press is said to wait');

    // One line, most binding first: a Stop asked, then this Mac's own refusal, then the press its record still holds.
    const refusedHere = 'Not applied: another change is being applied there';
    const refusalNote = { text: refusedHere, tone: 'danger', alone: false };
    const beside = row({ change: finishWaits }, { note: refusalNote })[1][1];
    assert.equal(result(beside), `${refusedHere}. Finish on its own until 21:00, asked at 18:39: not confirmed there yet; `
        + 'it may still take effect. To keep Stop after 15 min instead, press it.', 'a refusal here registered nothing: the held press still stands');
    assert.match(beside, /data-tone="danger"/);
    const ranked = row({ change: finishWaits }, { note: refusalNote, panicked: true })[1][1];
    assert.equal(result(ranked), `${PANIC_PRESS} ${refusedHere}. Finish on its own until 21:00, asked at 18:39: `
        + 'not confirmed there yet; it may still take effect.', 'Panic, the refusal and the earlier choice stay distinct');
    const uncertainNote = { text: 'Not applied yet: its computer did not answer; the next read says what holds there.', tone: 'warn', alone: true };
    const replaced = row({ change: finishWaits }, { note: uncertainNote })[1][1];
    assert.equal(result(replaced), uncertainNote.text,
        'an answer that may have replaced the held press is said alone until the next read');

    // Two copies of its record nothing orders: neither choice nor end, and no press said to be able to apply.
    const unsure = row({ change: finishWaits, confirmed: false, ends_at: null, unordered: true })[1][1];
    assert.equal(result(unsure), 'Finish on its own until 21:00, asked at 18:39: what became of it there is not known yet; the next read says.');
    assert.match(unsure, /data-tone="warn"/);
    assert.doesNotMatch(unsure, /aria-checked="true"|data-remote-keep|[^\w]disabled/, 'both choices stay pressable to settle it');
    assert.equal(result(row({ change: null, confirmed: false, ends_at: null, unordered: true })[1][1]),
        'What holds there is not known yet; the next read says.');
    assert.equal(result(row({ change: { ...finishWaits, state: 'not_applied', code: 'conflict' }, confirmed: false, ends_at: null, unordered: true })[1][1]),
        'Finish on its own until 21:00, asked at 18:39: not applied there (conflict).', 'a refusal settled there stays one, whichever copy is later');
});

test('over a confirmed Finish, Stop is said to run past its cutoff while this Mac answers, up to a bound when one is known', () => {
    const note = (extra) => sessionRows({ ...SESSION, files_waiting: [], policy: 'finish_until', finish_until: at(20, 45), ends_at: at(20, 45) + 30, ...extra },
        { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 })[1][1].match(/<span class="remote-session-note">([^<]*)<\/span>/)[1];
    const ENDS = `${APPLIES_NOW} Permission ends at 20:45; if the build-box engine is running, it stops this work.`;
    const RENEWS = 'Choosing Stop renews its permission while MacBook Pro answers, so it can run past 20:45';
    assert.equal(note({}), `${ENDS} ${RENEWS}.`, 'no bound: renewals can carry it past the cutoff for as long as this Mac answers');
    assert.equal(note({ bound_at: at(23, 0) }), `${ENDS} ${RENEWS}. This task&#39;s time limit is 23:00.`);
    assert.equal(note({ bound_at: at(20, 45) + 30 }), `${ENDS} ${RENEWS}:00. This task&#39;s time limit is 20:45:30.`);
    assert.equal(note({ bound_at: at(20, 45) }), `${ENDS} This task&#39;s time limit is 20:45:00.`, 'a bound at its cutoff: Stop reaches no further');
    for (const [why, extra] of [['its Stop was asked', { stop_requested: true }], ['its deadline is being enforced', { deadline_state: 'enforcing' }],
        ['Stop is the choice', { policy: 'stop' }], ['nothing is confirmed', { confirmed: false, ends_at: null }]]) {
        assert.doesNotMatch(note(extra), /Choosing Stop/, why);
    }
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

test('a press says Applying… while it waits, then its own outcome; no answer at all leaves no end and no choice, never "not applied"', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    let pending, hold = false;
    const held = [];  // reads kept open: the read a press follows with says nothing while one is out
    // The host numbers each write of the record (`record_revision`): the answer that confirms Finish is a later write.
    const listing = { connections: [], sessions: [{ ...SESSION, files_waiting: [], record_revision: 1 }], panic: [], places: [] };
    const api = { engineConnections: () => (hold ? new Promise((resolve) => held.push(() => resolve(listing))) : Promise.resolve(listing)),
        remoteSessionPermission: () => new Promise((resolve, reject) => { pending = { resolve, reject }; }) };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    const line = () => record.root.querySelector('[data-remote-result]');
    const result = () => line().textContent;
    const choice = (name) => record.root.querySelector(`[data-remote-policy="${name}"]`);
    const checked = () => ['stop', 'finish_until'].filter((name) => choice(name).getAttribute('aria-checked') === 'true');
    const runsOn = () => record.root.querySelector('.remote-session-facts').querySelector('dd').textContent;
    const endNote = () => record.root.querySelector('.remote-session-note').textContent;
    const press = () => page.fire('click', { target: choice('finish_until') });
    const readsBack = async () => { for (const answer of held.splice(0)) answer(); await settle(); };
    const KNOWN = /stops no later than 18:53:00/;
    const UNKNOWN = /deadline not confirmed yet/;
    const NO_END = `${APPLIES_NOW} Its end is not confirmed yet.`;
    try {
        remote.update();
        await settle();
        assert.match(runsOn(), KNOWN);
        assert.deepEqual(checked(), ['stop']);
        hold = true;
        await press();
        assert.equal(result(), 'Applying…');
        assert.equal(choice('finish_until').getAttribute('aria-busy'), 'true');
        assert.match(runsOn(), UNKNOWN, 'while a press waits, the end it may move is no one\'s promise');
        assert.equal(endNote(), NO_END);
        assert.deepEqual(checked(), ['stop'], 'the choice shown is still the one its engine last confirmed');
        pending.resolve({ outcome: 'unconfirmed', code: 'daemon_unreachable' });
        await settle();
        assert.equal(result(), 'Not confirmed: whether it reached its computer is not known (daemon_unreachable); the next read says what holds there.');
        assert.equal(line().getAttribute('data-tone'), 'warn', 'it may or may not have reached its engine: a warning, not a refusal, never "sent"');
        assert.deepEqual(checked(), [], 'sent and not confirmed: no choice stands until a read says what holds there');
        assert.match(runsOn(), UNKNOWN, 'and no older end is promised');
        assert.equal(endNote(), NO_END);
        await readsBack();  // the next read has said what holds there: the warning has nothing left to add
        assert.equal(result(), '');
        assert.equal(line().getAttribute('data-tone'), null);
        assert.deepEqual(checked(), ['stop']);
        assert.match(runsOn(), KNOWN, 'fresh facts bring the end back');
        await press();
        pending.resolve({ outcome: 'pending' });  // an earlier change there is not confirmed yet: this one changed nothing
        await settle();
        assert.equal(result(), 'Not applied yet: an earlier change there is still unconfirmed; the next read says what holds there.');
        assert.equal(line().getAttribute('data-tone'), 'warn', 'it names the next read as the one that settles it');
        assert.deepEqual(checked(), ['stop'], 'a press that moved nothing leaves what its engine confirmed');
        assert.match(runsOn(), KNOWN);
        await readsBack();
        assert.equal(result(), '');
        await press();
        pending.reject(new TypeError('Failed to fetch'));  // this Mac's request got no answer: it may have been applied
        await settle();
        assert.equal(result(), 'Not confirmed: its answer did not come (Failed to fetch); the next read says what holds there.');
        assert.equal(line().getAttribute('data-tone'), 'warn');
        assert.deepEqual(checked(), [], 'a lost answer leaves no confirmed choice');
        assert.match(runsOn(), UNKNOWN, 'and the old end, which Finish may have moved, is not said');
        await readsBack();
        assert.equal(result(), '');
        assert.deepEqual(checked(), ['stop']);
        await press();
        pending.reject(Object.assign(new Error('its stop was asked'), { status: 409 }));
        await settle();
        assert.equal(result(), 'Not applied: its stop was asked');
        assert.equal(line().getAttribute('data-tone'), 'danger', 'this Mac\'s own refusal changed nothing');
        assert.deepEqual(checked(), ['stop'], 'a refusal leaves the last confirmed choice');
        assert.match(runsOn(), /Last confirmed deadline: 18:53:00/);
        assert.doesNotMatch(runsOn(), KNOWN, 'only a current read can vouch for the old deadline again');
        await readsBack();
        assert.equal(result(), 'Not applied: its stop was asked', 'a refusal stays through a read that shows nothing new of its choice');
        assert.match(runsOn(), KNOWN);
        await press();
        pending.resolve({ outcome: 'set', view: { policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0), confirmed: true, change: null,
            record_revision: 3 } });
        await settle();
        assert.equal(result(), '', 'a confirmed choice shows itself, and the next press cleared the refusal');
        assert.deepEqual(checked(), ['finish_until']);
        assert.match(runsOn(), /stops no later than 21:00:00/, 'the time comes only from the answer that confirmed it');
        assert.equal(choice('finish_until').textContent, 'Finish on its own until 21:00');
    } finally { remote.destroy(); await readsBack(); }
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

/** A room whose every read stays open until the scene answers it (oldest first), with this Mac's clock in its hands. Its
 *  session's record is numbered as the host numbers it (`record_revision`): `write` is one more write there. */
function heldReadsRoom(t, { session, permission, withPanic = false, runs = ['run-9'] }) {
    const env = setup(t);
    const { page, note } = roomPage(env);
    const record = cardWithRuns(page, runs);
    const clock = { now: at(18, 40) * 1000 };
    t.mock.method(Date, 'now', () => clock.now);
    const scene = { listed: { ...SESSION, files_waiting: [], record_revision: 1, ...session }, reads: [] };
    const api = { engineConnections: () => new Promise((resolve, reject) => scene.reads.push(Object.assign(resolve, { reject }))),
        remoteSessionPermission: permission };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: withPanic ? env.window : null });
    const choice = (name) => record.root.querySelector(`[data-remote-policy="${name}"]`);
    const line = () => record.root.querySelector('[data-remote-result]');
    return Object.assign(scene, {
        clock, record, remote, choice, page, doc: env.document,
        checked: () => ['stop', 'finish_until'].filter((name) => choice(name).getAttribute('aria-checked') === 'true'),
        said: () => [line().textContent, line().getAttribute('data-tone')],
        runsOn: () => record.root.querySelector('.remote-session-facts').querySelector('dd').textContent,
        panic: () => { env.window.dispatchEvent({ type: 'ouro:panic' }); return note.textContent; },
        press: (name) => page.fire('click', { target: choice(name) }),
        write: (facts) => (scene.listed = { ...scene.listed, ...facts, record_revision: scene.listed.record_revision + 1 }),
        answerRead: async () => { scene.reads.shift()({ sessions: [scene.listed] }); await settle(); },
        failRead: async () => { scene.reads.shift().reject(Object.assign(new Error('HTTP 502'), { status: 502 })); await settle(); },
        // A later read: a card naming a run no read placed asks again once 2 s have passed.
        readAgain: async () => { clock.now += 2001; remote.update(); await scene.answerRead(); },
        close: async () => { remote.destroy(); for (const resolve of scene.reads.splice(0)) resolve({ sessions: [scene.listed] }); await settle(); },
    });
}
/** A press's answer carries its record alone (remote_deadline.view), never what only a listing adds to it. */
const recordOf = (facts) => Object.fromEntries(Object.entries(facts)
    .filter(([key]) => !['invocation_id', 'run_id', 'started_here', 'files_waiting'].includes(key)));
const heldFinish = (when, extra = {}) => ({ policy: 'finish_until', finish_until: at(21, 0), at: when, state: 'unconfirmed',
    code: 'daemon_unreachable', ...extra });
const heldStop = (when, extra = {}) => ({ policy: 'stop', finish_until: null, at: when, state: 'unconfirmed', code: 'daemon_unreachable', ...extra });
const KEEP_STOP = 'To keep Stop after 15 min instead, press it.';

test('HTTP 408 on session permission leaves the choice and deadline unknown until a fresh read', async (t) => {
    const writes = [];
    const room = heldReadsRoom(t, { session: { refused_code: 'run_deadline_frozen',
        change: heldFinish(at(18, 39), { finish_until: at(20, 30) }) },
        permission: async (id, body) => { writes.push([id, body]); throw Object.assign(new Error('HTTP 408'), { status: 408 }); } });
    try {
        room.remote.update();
        await room.answerRead();
        assert.deepEqual(room.checked(), ['stop']);
        assert.match(room.said()[0], /asked at 18:39/);
        room.clock.now += 2001; room.remote.update();  // a read begun before the press
        await room.press('finish_until');
        await settle();
        const unconfirmed = () => {
            assert.deepEqual(room.said(), ['Not confirmed: its answer did not come (HTTP 408); the next read says what holds there.', 'warn']);
            assert.deepEqual(room.checked(), []);
            assert.match(room.runsOn(), /deadline not confirmed yet/);
            assert.doesNotMatch(room.runsOn(), /did not accept|18:53/);
        };
        unconfirmed();
        await room.answerRead();
        unconfirmed();
        room.write({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0), change: null, refused_code: '' });
        await room.answerRead();
        assert.deepEqual(room.checked(), ['finish_until']);
        assert.match(room.runsOn(), /stops no later than 21:00:00/);
        assert.deepEqual(room.said(), ['', null]);
        assert.deepEqual(writes, [['inv-1', { policy: 'finish_until', finish_until: at(21, 0) }]], 'the timed-out POST was not retried');
    } finally { await room.close(); }
});

// The second GET takes an older snapshot than the first one: run both response orders independently.
for (const arrivesFirst of [true, false]) {
    for (const [fact, observed] of [
        ['terminal', { ended: 'cancelled', state: 'terminal', record_revision: 3, ends_at: null }],
        ['owed Stop', { stop_owed: true }], ['requested Stop', { stop_requested: true }],
        ['lost read-back', { record_revision: 3, ends_at: null, change: heldFinish(at(18, 40)), unreachable_since: at(18, 40), refused_code: '' }],
        ['a later Finish', { record_revision: 3, policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0) }],
    ]) {
        test(`${fact} survives reverse GET snapshots (${arrivesFirst ? 'observed first' : 'observed last'})`, async (t) => {
            const withPanic = fact === 'a later Finish';
            const room = heldReadsRoom(t, { permission: async () => ({ outcome: 'pending' }), withPanic });
            // The DOM fixture must capture the real timer, not the mock it would restore on teardown.
            if (withPanic) t.mock.timers.enable({ apis: ['setTimeout'] });
            const row = { ...room.listed, record_revision: 2, files_waiting: [{ path: 'listed.log', bytes: 0 }],
                refused_code: fact === 'lost read-back' ? 'run_deadline_frozen' : '' };
            const witnessed = { ...row, ...observed, files_waiting: [{ path: 'older-listing.log', bytes: 0 }] };
            const listing = (session) => ({ sessions: [session], ...(withPanic ? { panic: [
                { computer: 'vps', unconfirmed: 1, finishing: Number(session.policy === 'finish_until'), latest_end: session.ends_at, ends_unknown: 0 },
                { computer: 'lab', unconfirmed: 1, finishing: 0, latest_end: at(20, 0), ends_unknown: 0 },
            ] } : {}) });
            const controls = () => room.record.root.querySelectorAll('[data-remote-policy]');
            const proof = () => {
                if (fact === 'terminal') {
                    assert.equal(controls().length, 0);
                    assert.match(room.runsOn(), /cancelled there/);
                } else if (fact === 'lost read-back') {
                    assert.match(room.runsOn(), /deadline not confirmed yet/);
                    assert.doesNotMatch(room.runsOn(), /did not accept|18:53/);
                    assert.match(room.record.footEl.textContent, /Unconfirmed.*its end is not confirmed yet/s);
                } else if (withPanic) {
                    assert.match(room.runsOn(), /stops no later than 21:00:00/);
                } else {
                    assert.equal(controls().length, 2);
                    assert.ok([...controls()].every((button) => button.disabled));
                    assert.match(room.record.footEl.textContent, /Stop asked, not confirmed/);
                }
            };
            try {
                room.remote.update(); await room.answerRead();
                room.clock.now += 2001; room.remote.update(); // poll dispatches first, snapshots second
                await room.press('finish_until'); await settle(); // its POST forces a second GET while the poll is live
                assert.equal(room.reads.length, 2);
                const [first, second] = room.reads;
                if (arrivesFirst) { first(listing(witnessed)); await settle(); proof(); }
                second(listing(row)); await settle();
                if (!arrivesFirst) { first(listing(witnessed)); await settle(); }
                room.reads.splice(0, 2);  // Until both have answered, close() still owns their resolution on failure.
                proof();
                if (fact === 'lost read-back') assert.match(room.said()[0], /may still take effect/);
                const files = room.record.root.querySelector('.remote-session-files');
                assert.deepEqual([...files.querySelectorAll('span')].map((name) => name.textContent), ['listed.log'],
                    'only the newest listing’s file names are used');
                if (withPanic) {
                    const said = room.panic();
                    assert.equal(room.reads.length, 0, 'Panic paints immediately without waiting for another GET');
                    assert.match(said, /build-box: Panic receipt unconfirmed; when the last stops is not confirmed yet/);
                    assert.doesNotMatch(said, /18:53|allowed to finish/);
                    assert.match(said, /lab-gpu: Panic receipt unconfirmed; latest recorded deadline: 20:00:00/);
                }
            } finally {
                try { await room.close(); } finally { if (withPanic) t.mock.timers.reset(); }
            }
        });
    }
}

for (const chosen of ['stop', 'finish_until']) {
    test(`the refused ${chosen} press and a still-live earlier opposite are shown together, and Keep is bounded`, async (t) => {
        const writes = [];
        const until = at(20, 44) + 30;
        const keepingFinish = chosen === 'finish_until';
        const saved = keepingFinish ? { policy: chosen, finish_until: at(21, 0), ends_at: until + 0.75, bound_at: at(20, 45) } : {};
        const earlier = keepingFinish ? heldStop(at(18, 39)) : heldFinish(at(18, 39));
        const expected = keepingFinish ? { policy: chosen, finish_until: until } : { policy: chosen };
        const room = heldReadsRoom(t, { session: { ...saved, change: earlier }, permission: async (id, body) => {
            writes.push([id, body]);
            const refused = (keepingFinish ? heldFinish : heldStop)(at(18, 40), { finish_until: expected.finish_until ?? null,
                state: 'not_applied', code: 'revision_conflict' });
            if (writes.length === 1) return { outcome: 'refused', view: recordOf(room.write({ change: refused, pending_change: earlier })) };
            const { pending_change: _earlier, ...view } = recordOf(room.write({ change: null, pending_change: null }));
            return { outcome: 'set', view };  // an absent optional field also clears the earlier choice
        } });
        try {
            room.remote.update(); await room.answerRead();
            await room.press(chosen); await settle();
            const both = () => {
                const [words, tone] = room.said();
                assert.match(words, /asked at 18:40: not applied there \(revision_conflict\)/);
                assert.match(words, /Earlier choice: [^.]+asked at 18:39: not confirmed there yet; it may still take effect/);
                assert.match(words, keepingFinish ? /To keep Finish on its own until 20:44:30 instead/ : /To keep Stop after 15 min instead/);
                assert.equal(tone, 'danger');
                assert.deepEqual(room.checked(), [chosen]);
                assert.equal(room.choice(chosen).hasAttribute('data-remote-keep'), true);
            };
            both(); // the POST already carries both; no separate GET required to display them
            assert.equal(room.reads.length, 1);
            await room.answerRead(); both();
            await room.press(chosen); await settle();
            assert.deepEqual(writes, [['inv-1', expected], ['inv-1', expected]]);
            assert.deepEqual(room.said(), ['', null]);
            assert.equal(room.choice(chosen).hasAttribute('data-remote-keep'), false);
            await room.answerRead();
        } finally { await room.close(); }
    });
}

for (const applied of [false, true]) {
    test(`record_busy without a view waits for a fresh read (${applied ? 'applied' : 'never registered'})`, async (t) => {
        const writes = [];
        const room = heldReadsRoom(t, { session: { change: heldFinish(at(18, 39), { finish_until: at(20, 30) }) },
            permission: async (id, body) => { writes.push([id, body]); return { outcome: 'record_busy', code: 'locked' }; } });
        try {
            room.remote.update();
            await room.answerRead();
            assert.deepEqual(room.checked(), ['stop']);
            assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), true);

            room.clock.now += 2001; room.remote.update();  // a read begun before the press
            await room.press('finish_until');
            await settle();
            const unconfirmed = () => {
                const [words, tone] = room.said();
                assert.match(words, /^Not confirmed: .*may already have applied/);
                assert.doesNotMatch(words, /Not applied|asked at 18:39/);
                assert.equal(tone, 'warn');
                assert.deepEqual(room.checked(), []);
                assert.match(room.runsOn(), /deadline not confirmed yet/);
                assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), false);
            };
            unconfirmed();
            await room.answerRead();
            unconfirmed();  // an older read must not bring back the previous choice, deadline or intent
            if (applied) room.write({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0), change: null });
            await room.answerRead();
            assert.deepEqual(writes, [['inv-1', { policy: 'finish_until', finish_until: at(21, 0) }]]);
            assert.deepEqual(room.checked(), [applied ? 'finish_until' : 'stop']);
            if (applied) {
                assert.deepEqual(room.said(), ['', null]);
                assert.match(room.runsOn(), /stops no later than 21:00:00/);
            } else {
                assert.match(room.said()[0], /Finish on its own until 20:30, asked at 18:39: .*may still take effect/);
                assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), true);
                assert.match(room.runsOn(), /Last confirmed deadline: 18:53:00/);
            }
        } finally { await room.close(); }
    });
}

test('a press its computer did not answer waits for the next renewal until a later read shows it applied or refused', async (t) => {
    const writes = [];
    let reply = () => ({});
    const room = heldReadsRoom(t, { permission: async (id, body) => { writes.push([id, body]); return reply(body); } });
    try {
        room.remote.update();
        await room.answerRead();
        assert.deepEqual(room.checked(), ['stop']);
        assert.equal(room.choice('finish_until').getAttribute('data-until'), String(at(21, 0)));

        // Its computer does not answer: its record, carried by the answer, holds the press for the next renewal.
        reply = () => ({ outcome: 'unreachable', code: 'daemon_unreachable', message: 'no tunnel',
            view: recordOf(room.write({ change: heldFinish(at(18, 40)) })) });
        await room.press('finish_until');
        await settle();
        assert.deepEqual(writes, [['inv-1', { policy: 'finish_until', finish_until: at(21, 0) }]]);
        const waiting = `Finish on its own until 21:00, asked at 18:40: not confirmed there yet; it may still take effect. ${KEEP_STOP}`;
        assert.deepEqual(room.said(), [waiting, 'warn'], 'not confirmed yet and still able to take effect: never sent, never not applied');
        assert.deepEqual(room.checked(), ['stop'], 'the choice shown is still the one its engine confirmed');
        assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), true);
        assert.match(room.runsOn(), /Last confirmed deadline: 18:53:00/, 'its prior deadline is still available as an observation');
        await room.answerRead();  // the read that follows the press holds it too
        assert.deepEqual(room.said(), [waiting, 'warn']);

        // A later renewal carried it and its engine refused it: the held words leave with the press, and why is said.
        room.write({ change: heldFinish(at(18, 40), { state: 'not_applied', code: 'run_deadline_frozen' }) });
        await room.readAgain();
        assert.deepEqual(room.said(), ['Finish on its own until 21:00, asked at 18:40: not applied there (run_deadline_frozen).', 'danger']);
        assert.deepEqual(room.checked(), ['stop']);
        assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), false, 'nothing waits there any more to keep the choice from');

        // Pressed again, with its record unreadable just then: the answer says it for itself until the next read.
        reply = () => {
            room.write({ change: heldFinish(at(18, 41)) });
            return { outcome: 'unreachable', code: 'daemon_unreachable', message: 'no tunnel' };
        };
        room.clock.now = at(18, 41) * 1000;
        await room.press('finish_until');
        await settle();
        assert.deepEqual(writes.at(-1), ['inv-1', { policy: 'finish_until', finish_until: at(21, 0) }]);
        assert.deepEqual(room.said(), ['Not applied yet: its computer did not answer (no tunnel); the next read says what holds there.', 'warn'],
            'never the refusal of the press it may have replaced, never "sent"');
        assert.deepEqual(room.checked(), ['stop'], 'its computer was not reached: the confirmed choice and its end stand');
        assert.match(room.runsOn(), /stops no later than 18:53:00/);
        await room.answerRead();  // the read after it: its record holds the press, and says so instead
        assert.deepEqual(room.said(), [`Finish on its own until 21:00, asked at 18:41: not confirmed there yet; it may still take effect. ${KEEP_STOP}`,
            'warn']);

        // The next renewal carried it and it applied: nothing is left to say; the choice and its end show it.
        room.write({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0) + 30, change: null });
        await room.readAgain();
        assert.deepEqual(room.said(), ['', null]);
        assert.deepEqual(room.checked(), ['finish_until']);
        assert.match(room.runsOn(), /stops no later than 21:00:30/);
        assert.equal(room.choice('finish_until').textContent, 'Finish on its own until 21:00');
    } finally { await room.close(); }
});

test('pressed again, the selected choice keeps itself over the press held for the other, with the payload its gesture began with', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    let now = at(18, 40) * 1000;
    t.mock.method(Date, 'now', () => now);
    let session = { ...SESSION, files_waiting: [], change: heldFinish(at(18, 39)) };
    const calls = [];
    const api = { engineConnections: async () => ({ sessions: [session] }),
        remoteSessionPermission: async (id, body) => {
            calls.push([id, body]);  // its computer answers: the press lands, in place of the one its record held
            session = { ...session, policy: body.policy, finish_until: body.finish_until ?? null, change: null };
            return { outcome: 'set', view: { ...session } };
        } };
    const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: null });
    t.after(() => remote.destroy());
    const stop = () => record.root.querySelector('[data-remote-policy="stop"]');
    const finish = () => record.root.querySelector('[data-remote-policy="finish_until"]');
    const result = () => record.root.querySelector('[data-remote-result]').textContent;
    const pointer = (type, target) => page.fire(type, { target, button: 0, pointerId: 7, pointerType: 'mouse', isPrimary: true });
    const release = async (target) => { await pointer('pointerup', target); await page.fire('click', { target, detail: 1, pointerId: 7 }); };
    const tap = async (target) => { await pointer('pointerdown', target); await release(target); await settle(); };
    const readAgain = async (next) => { session = next; now += 2001; remote.update(); await settle(); };

    remote.update(); await settle();
    assert.equal(stop().getAttribute('aria-checked'), 'true');
    assert.equal(stop().hasAttribute('data-remote-keep'), true);
    await tap(stop());
    assert.deepEqual(calls, [['inv-1', { policy: 'stop' }]], 'Stop over the held Finish, as it is: nothing longer');
    assert.equal(stop().hasAttribute('data-remote-keep'), false, 'once it landed nothing is left to keep it from');
    assert.equal(result(), '');
    calls.length = 0;

    await pointer('pointerdown', stop());  // the selected Stop with nothing to keep it from
    await readAgain({ ...session, change: heldFinish(at(18, 41)) });
    assert.equal(stop().hasAttribute('data-remote-keep'), true);
    await release(stop());
    assert.deepEqual(calls, [], 'a gesture begun on a choice that sent nothing never sends');

    await pointer('pointerdown', stop());
    await readAgain({ ...session, change: heldFinish(at(18, 41), { state: 'not_applied', code: 'run_deadline_frozen' }) });
    await release(stop());
    assert.deepEqual(calls, [], 'its record refused the held press meanwhile: nothing is left to keep the choice from');

    await readAgain({ ...session, change: heldFinish(at(18, 42)) });
    await pointer('pointerdown', stop());
    await readAgain({ ...session, policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0), change: null });  // it landed
    assert.equal(stop().getAttribute('aria-checked'), 'false');
    await release(stop());
    assert.deepEqual(calls, [], 'a gesture begun as a keep never becomes an ordinary choice with the same payload');
    await tap(stop());
    assert.deepEqual(calls, [['inv-1', { policy: 'stop' }]], 'a fresh gesture chooses Stop');
    calls.length = 0;

    // Finish over a held Stop: no later than the time saved for it and its confirmed end, in whole seconds.
    await readAgain({ ...session, policy: 'finish_until', finish_until: at(21, 0), ends_at: at(20, 46) + 30.75, change: heldStop(at(18, 43)) });
    assert.equal(finish().getAttribute('aria-checked'), 'true');
    assert.equal(finish().getAttribute('data-until'), String(at(20, 46) + 30));
    assert.equal(finish().textContent, 'Finish on its own until 20:46', 'its label still names where its engine confirmed it ends');
    assert.match(result(), /To keep Finish on its own until 20:46:30 instead, press it\.$/);
    await page.fire('keydown', { target: finish(), key: ' ' });
    await page.fire('click', { target: finish(), detail: 0 });
    await settle();
    assert.deepEqual(calls, [['inv-1', { policy: 'finish_until', finish_until: at(20, 46) + 30 }]],
        'by keyboard too: never the later time saved for it, never the rolling offer');
    calls.length = 0;

    await readAgain({ ...session, finish_until: at(20, 45), ends_at: null, change: heldStop(at(18, 44)) });
    assert.equal(finish().getAttribute('data-until'), String(at(20, 45)));
    assert.equal(finish().textContent, 'Finish on its own', 'no confirmed end is named; the press names its own cutoff');
    assert.match(result(), /To keep Finish on its own until 20:45:00 instead, press it\.$/);
    await pointer('pointerdown', finish());
    await readAgain({ ...session, ends_at: at(20, 44) + 15 });
    assert.equal(finish().getAttribute('data-until'), String(at(20, 44) + 15));
    await release(finish());
    assert.deepEqual(calls, [], 'the gesture began on another cutoff');
    await tap(finish());
    assert.deepEqual(calls, [['inv-1', { policy: 'finish_until', finish_until: at(20, 44) + 15 }]]);
    calls.length = 0;

    await readAgain({ ...session, change: heldStop(at(18, 45)) });
    assert.equal(finish().hasAttribute('data-remote-keep'), true);
    await pointer('pointerdown', finish());
    await readAgain({ ...session, stop_requested: true });
    assert.equal(finish().disabled, true);
    assert.equal(finish().hasAttribute('data-remote-keep'), false);
    assert.equal(result(), `${RECORDED_STOP} Stop after 15 min, asked at 18:45: not confirmed there yet; if already sent, it may still take effect.`);
    await release(finish());
    assert.deepEqual(calls, [], 'nothing lengthens a session whose Stop was asked');
});

test('a stale answer never takes back a press asked later, and a refusal here is said beside the press its record still holds', async (t) => {
    let answer;
    const room = heldReadsRoom(t, { permission: () => new Promise((resolve, reject) => { answer = { resolve, reject }; }) });
    const refuse = () => answer.reject(Object.assign(new Error('another change is being applied there'), { status: 409 }));
    try {
        room.remote.update();
        await room.answerRead();

        // A read begun before the press and answered after it shows the session as it was: the press's answer, a later
        // write of its record, stands.
        room.clock.now += 2001; room.remote.update();
        await room.press('finish_until');
        const pressed = { ...room.listed, change: heldFinish(at(18, 40)), record_revision: 2 };
        answer.resolve({ outcome: 'unreachable', code: 'daemon_unreachable', message: 'no tunnel', view: recordOf(pressed) });
        await settle();
        assert.equal(room.reads.length, 2, 'the read begun before the press, and the one after its answer');
        const waiting = `Finish on its own until 21:00, asked at 18:40: not confirmed there yet; it may still take effect. ${KEEP_STOP}`;
        await room.answerRead();
        assert.deepEqual(room.said(), [waiting, 'warn']);
        room.listed = pressed;
        await room.answerRead();
        assert.deepEqual(room.said(), [waiting, 'warn']);

        // Another window pressed later: an answer carrying a write made before that press never takes it back.
        room.clock.now = at(18, 41) * 1000;
        await room.press('stop');  // keep Stop
        const kept = room.write({ change: heldStop(at(18, 41)) });  // its record as this press's answer carries it
        room.clock.now += 2001; room.remote.update();
        room.write({ change: heldFinish(at(18, 42)) });  // then the other window's press, one write later
        await room.answerRead();
        answer.resolve({ outcome: 'unreachable', code: 'daemon_unreachable', message: 'no tunnel', view: recordOf(kept) });
        await settle();
        const later = `Finish on its own until 21:00, asked at 18:42: not confirmed there yet; it may still take effect. ${KEEP_STOP}`;
        assert.deepEqual(room.said(), [later, 'warn'], 'the press asked later stands');
        await room.answerRead();
        assert.deepEqual(room.said(), [later, 'warn']);

        // The same press settled there before its own answer came: the settled word, a later write, stands over it.
        room.clock.now = at(18, 43) * 1000;
        await room.press('stop');
        const held = room.write({ change: heldStop(at(18, 43), { code: 'run_deadline_frozen' }) });  // held for the next renewal
        room.clock.now += 2001; room.remote.update();
        room.write({ change: heldStop(at(18, 43), { state: 'not_applied', code: 'run_deadline_frozen' }) });  // which refused it
        await room.answerRead();
        answer.resolve({ outcome: 'refused', code: 'run_deadline_frozen', message: 'frozen', view: recordOf(held) });
        await settle();
        const refused = 'Stop after 15 min, asked at 18:43: not applied there (run_deadline_frozen).';
        assert.deepEqual(room.said(), [refused, 'danger']);
        await room.answerRead();
        assert.deepEqual(room.said(), [refused, 'danger']);

        // This Mac refused a keep (409): it registered nothing, so the press its record holds is said after the refusal.
        room.clock.now = at(18, 44) * 1000;
        room.write({ change: heldFinish(at(18, 44)) });
        await room.readAgain();
        await room.press('stop');
        refuse();
        await settle();
        const beside = 'Not applied: another change is being applied there. Finish on its own until 21:00, asked at 18:44: '
            + `not confirmed there yet; it may still take effect. ${KEEP_STOP}`;
        assert.deepEqual(room.said(), [beside, 'danger']);
        assert.deepEqual(room.checked(), ['stop'], 'a refusal here changed nothing there');
        room.write({ ends_at: at(18, 54) });  // a renewal moved its end: nothing new of its choice
        await room.answerRead();
        assert.deepEqual(room.said(), [beside, 'danger'], 'the refusal stays through a read with nothing new of its choice');
        room.write({ change: heldStop(at(18, 45)) });  // another window kept Stop meanwhile
        await room.readAgain();
        assert.deepEqual(room.said(), ['Stop after 15 min, asked at 18:45: not confirmed there yet; it may still take effect.', 'warn'],
            'a fresh fact of its choice makes the refusal out of date');

        // Refused here again, then another window's Finish lands there: the refusal goes, and Finish is the choice.
        room.write({ change: heldFinish(at(18, 46)) });
        await room.readAgain();
        await room.press('stop');
        refuse();
        await settle();
        assert.equal(room.said()[1], 'danger');
        room.write({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0) + 30, change: null });
        await room.answerRead();
        assert.deepEqual(room.said(), ['', null]);
        assert.deepEqual(room.checked(), ['finish_until']);
    } finally { await room.close(); }
});

for (const [what, outcome, brings] of [['its Stop', 'stopping', { stop_requested: true }],
    ['its end', 'terminal', { ended: 'cancelled', state: 'terminal', stop_requested: true, ends_at: null, confirmed: false }]]) {
    test(`an answer that brings ${what} outweighs a press the listing shows asked later`, async (t) => {
        let answer;
        const room = heldReadsRoom(t, { session: { change: heldFinish(at(18, 39)) },
            permission: () => new Promise((resolve) => { answer = resolve; }) });
        try {
            room.remote.update();
            await room.answerRead();
            await room.press('stop');  // keep Stop over the held Finish
            room.write({ change: heldStop(at(18, 40)) });  // registered there
            room.clock.now += 2001; room.remote.update();
            const listed = room.write({ change: heldFinish(at(18, 41)) });  // another window pressed Finish again
            await room.answerRead();
            // Then its Stop was asked there, marked beside a record that stays as listed, or its run ended, one write more.
            answer({ outcome, view: recordOf(brings.ended ? room.write(brings) : { ...listed, ...brings }) });
            await settle();
            if (brings.ended) {
                assert.match(room.runsOn(), /cancelled there/);
                assert.equal(room.record.root.querySelector('[data-remote-policy]'), null, 'an ended session offers nothing');
            } else {
                assert.deepEqual(room.said(), [`${RECORDED_STOP} Finish on its own until 21:00, asked at 18:41: `
                    + 'not confirmed there yet; if already sent, it may still take effect.', 'warn']);
                for (const name of ['stop', 'finish_until']) {
                    assert.equal(room.choice(name).disabled, true, `${name}: nothing is offered once its Stop was asked`);
                    assert.equal(room.choice(name).hasAttribute('data-remote-keep'), false);
                }
            }
        } finally { await room.close(); }
    });
}

// The record's own number orders an answer and a listing, never which of them arrived last (#4917).
for (const answerFirst of [false, true]) {
    test(`a landed Stop never hides another window's Finish written after it, and Stop can still be kept (${answerFirst
        ? 'its answer first' : 'the listing first'}, the next read failing)`, async (t) => {
        const writes = [];
        let answer;
        const room = heldReadsRoom(t, { session: { change: heldFinish(at(18, 39)) },
            permission: (id, body) => { writes.push([id, body]); return new Promise((resolve) => { answer = resolve; }); } });
        const stop = () => room.choice('stop');
        const pointer = (type) => room.page.fire(type, { target: stop(), button: 0, pointerId: 7, pointerType: 'mouse', isPrimary: true });
        const click = () => room.page.fire('click', { target: stop(), detail: 1, pointerId: 7 });
        const later = `Finish on its own until 21:00, asked at 18:41: not confirmed there yet; it may still take effect. ${KEEP_STOP}`;
        try {
            room.remote.update();
            await room.answerRead();
            const radio = stop();
            radio.focus();
            await room.press('stop');  // keep Stop over the Finish another window asked at 18:39
            assert.deepEqual(writes, [['inv-1', { policy: 'stop' }]]);
            room.write({ change: heldStop(at(18, 40)) });  // registered there
            const landed = room.write({ change: null });  // and confirmed by its engine: the write its answer carries
            room.clock.now += 2001; room.remote.update();  // a read begun before that answer came
            room.write({ change: heldFinish(at(18, 41)) });  // another window's Finish, one write later
            if (answerFirst) {
                answer({ outcome: 'set', view: recordOf(landed) });
                await settle();
                assert.deepEqual(room.said(), ['', null], 'its own answer, the newest copy so far, says Stop landed');
                await room.answerRead();
            } else {
                await room.answerRead();
                answer({ outcome: 'set', view: recordOf(landed) });
                await settle();
            }
            const laterHolds = () => {
                assert.deepEqual(room.said(), [later, 'warn'], 'the later write holds, whichever came last');
                assert.deepEqual(room.checked(), ['stop']);
                assert.equal(stop().hasAttribute('data-remote-keep'), true, 'and Stop can be kept over it');
                assert.match(room.runsOn(), /Last confirmed deadline: 18:53:00/);
            };
            laterHolds();
            await room.failRead();  // the read that follows the answer fails: the last answer stands
            laterHolds();
            assert.equal(stop(), radio, 'the same radio, mounted through every repaint');
            assert.equal(room.doc.activeElement, radio, 'and focus stays where the owner left it');
            assert.equal(room.record.root.querySelectorAll('[data-remote-policy]').length, 2, 'still its two radios');

            await pointer('pointerdown');
            await room.page.fire('pointercancel', { target: stop(), pointerId: 7, isPrimary: true });
            await click();
            assert.equal(writes.length, 1, 'a cancelled gesture sends nothing');
            await pointer('pointerdown');
            await pointer('pointerup');
            await click();
            assert.deepEqual(writes, [['inv-1', { policy: 'stop' }], ['inv-1', { policy: 'stop' }]], 'a fresh gesture keeps Stop over it');
            answer({ outcome: 'pending' });
            await settle();
        } finally { await room.close(); }
    });
}

for (const [settled, landed] of [['confirmed there', true], ['refused there', false]]) {
    for (const answerFirst of [false, true]) {
        test(`a press a later read shows ${settled} outweighs its own older answer, and the listing keeps its own facts (${answerFirst
            ? 'its answer first' : 'the listing first'})`, async (t) => {
            let answer;
            const room = heldReadsRoom(t, { session: { files_waiting: SESSION.files_waiting },
                permission: () => new Promise((resolve) => { answer = resolve; }) });
            const note = () => room.record.root.querySelector('.remote-session-note').textContent;
            const settledThere = (stale = false) => {
                if (landed) {
                    assert.deepEqual(room.said(), ['', null]);
                    assert.deepEqual(room.checked(), ['finish_until']);
                    assert.match(room.runsOn(), stale ? /Last confirmed deadline: 21:00:30/ : /stops no later than 21:00:30/);
                    const current = `${APPLIES_NOW} Permission ends at 21:00; if the build-box engine is running, it stops this work.`;
                    const last = 'The current permission could not be checked. Last confirmed deadline: 21:00.';
                    assert.equal(note(), `${stale ? last : current} `
                        + 'Choosing Stop renews its permission while MacBook Pro answers, so it can run past 21:00.');
                } else {
                    assert.deepEqual(room.said(), ['Finish on its own until 21:00, asked at 18:40: not applied there (run_deadline_frozen).', 'danger']);
                    assert.deepEqual(room.checked(), ['stop']);
                    assert.match(room.runsOn(), stale ? /Last confirmed deadline: 18:53:00/ : /stops no later than 18:53:00/);
                    assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), false);
                }
                // An answer carries no files and no session id: those stay the listing's.
                assert.match(room.record.root.querySelector('.remote-session-files').textContent, /build\.log/);
                assert.equal(room.record.root.querySelector('[data-remote-release]').getAttribute('data-remote-release'), 'inv-1');
            };
            try {
                room.remote.update();
                await room.answerRead();
                room.clock.now += 2001; room.remote.update();  // a read begun before the press
                await room.press('finish_until');
                const held = room.write({ change: heldFinish(at(18, 40)) });  // its answer: held for the next renewal
                room.write(landed ? { policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0) + 30, change: null }
                    : { change: heldFinish(at(18, 40), { state: 'not_applied', code: 'run_deadline_frozen' }) });  // which that renewal settled
                const reply = () => answer({ outcome: 'unconfirmed', code: 'daemon_unreachable', message: 'no tunnel', view: recordOf(held) });
                if (answerFirst) {
                    reply();
                    await settle();
                    assert.deepEqual(room.said(), [`Finish on its own until 21:00, asked at 18:40: not confirmed there yet; it may still take effect. ${KEEP_STOP}`,
                        'warn'], 'its own answer, the newest copy so far, says the press is held');
                    await room.answerRead();
                } else {
                    await room.answerRead();
                    reply();
                    await settle();
                }
                settledThere();
                await room.failRead();  // the settled choice and files stand; its deadline is historical
                settledThere(true);
            } finally { await room.close(); }
        });
    }
}

test('a Stop marker can accompany an older copy: keep the intent without inferring its deadline', async (t) => {
    const room = heldReadsRoom(t, { session: { record_revision: null }, permission: async () => ({ outcome: 'stopping',
        view: { ...recordOf(room.listed), stop_owed: true, ends_at: at(19, 0) } }) });
    try {
        room.remote.update(); await room.answerRead();
        await room.press('finish_until'); await settle(); await room.failRead();
        assert.equal(room.choice('stop').disabled, true);
        assert.match(room.runsOn(), /deadline not confirmed yet/);
        assert.deepEqual(room.checked(), []);
    } finally { await room.close(); }
});

// Missing or null, a number orders nothing (CLIENT_CONTRACT.md: unknown); nor does one number on two different copies.
for (const [how, session] of [['no copy numbered', { record_revision: undefined }], ['copies numbered null', { record_revision: null }],
    ['two different copies under one number', {}]]) {
    test(`copies of a record nothing orders (${how}) confirm no choice and no end, and name the press as not known until a read begun after the answer`, async (t) => {
        let answer;
        const room = heldReadsRoom(t, { session, permission: () => new Promise((resolve) => { answer = resolve; }) });
        const unknown = () => {
            assert.deepEqual(room.said(), ['Finish on its own until 21:00, asked at 18:40: what became of it there is not known yet; the next read says.', 'warn']);
            assert.deepEqual(room.checked(), [], 'no choice is confirmed');
            assert.match(room.runsOn(), /deadline not confirmed yet/, 'and no end is said');
            assert.equal(room.choice('stop').hasAttribute('data-remote-keep'), false);
            assert.deepEqual(['stop', 'finish_until'].map((name) => room.choice(name).disabled), [false, false], 'both stay offered');
        };
        try {
            room.remote.update();
            await room.answerRead();
            room.clock.now += 2001; room.remote.update();  // a read begun before the press
            await room.press('finish_until');
            const pressed = { ...room.listed, change: heldFinish(at(18, 40)) };  // its record after the press, numbered as the listing is
            answer({ outcome: 'unreachable', code: 'daemon_unreachable', message: 'no tunnel', view: recordOf(pressed) });
            await settle();
            unknown();
            await room.answerRead();  // the read begun before the press: still nothing orders the two
            unknown();
            await room.failRead();  // the read that follows the answer fails: the last answer stands
            unknown();
            room.listed = pressed;
            await room.readAgain();  // a read begun after the answer says what holds there
            assert.deepEqual(room.said(), [`Finish on its own until 21:00, asked at 18:40: not confirmed there yet; it may still take effect. ${KEEP_STOP}`,
                'warn']);
            assert.deepEqual(room.checked(), ['stop']);
            assert.match(room.runsOn(), /Last confirmed deadline: 18:53:00/);
        } finally { await room.close(); }
    });
}

for (const [outcome, words] of [['set', 'What holds there is not known yet; the next read says.'],
    ['unconfirmed', 'Not confirmed: whether it reached its computer is not known; the next read says what holds there.']]) {
    test(`an answer "${outcome}" with an empty view carries no record: no choice and no end until the read after it`, async (t) => {
        let answer;
        const room = heldReadsRoom(t, { permission: () => new Promise((resolve) => { answer = resolve; }) });
        try {
            room.remote.update();
            await room.answerRead();
            await room.press('finish_until');
            answer({ outcome, view: {} });
            await settle();
            assert.deepEqual(room.said(), [words, 'warn']);
            assert.deepEqual(room.checked(), []);
            assert.match(room.runsOn(), /deadline not confirmed yet/);
            room.write({ policy: 'finish_until', finish_until: at(21, 0), ends_at: at(21, 0) + 30, change: null });
            await room.answerRead();
            assert.deepEqual(room.said(), ['', null]);
            assert.deepEqual(room.checked(), ['finish_until']);
            assert.match(room.runsOn(), /stops no later than 21:00:30/);
        } finally { await room.close(); }
    });
}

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

test('a terminal permission POST withdraws only its computer’s stale Panic count and promises until a current listing', async (t) => {
    const writes = [];
    const room = heldReadsRoom(t, { withPanic: true, session: { policy: 'finish_until', finish_until: at(21, 30), ends_at: at(21, 30) },
        permission: async (id, body) => {
            writes.push([id, body]);
            return { outcome: 'terminal', view: recordOf(room.write({ state: 'terminal', ended: 'cancelled', ends_at: null })) };
        } });
    t.mock.timers.enable({ apis: ['setTimeout'] });
    try {
        const before = { sessions: [room.listed], connections: [{ name: 'vps', owed_stops: { runs: 0, starts: 1 } }], panic: [
            { computer: 'vps', unconfirmed: 1, finishing: 1, latest_end: at(21, 30), ends_unknown: 0 },
            { computer: 'lab', unconfirmed: 1, finishing: 1, latest_end: at(20, 0), ends_unknown: 0 },
        ] };
        room.remote.update();
        room.reads.shift()(before);
        await settle();
        room.clock.now += 2001;
        room.remote.update(); // a listing begun before the POST; its count can be older even if it omits the session row
        await room.press('stop'); await settle();
        assert.match(room.runsOn(), /cancelled there/);
        assert.equal(room.choice('stop'), null);
        assert.equal(room.reads.length, 2, 'the earlier poll and the ordinary readback');
        const staleWithdrawn = (words) => {
            assert.match(words, /build-box: Panic receipt unconfirmed; number of sessions and stop time unknown/);
            assert.match(words, /1 session on lab-gpu: Panic receipt unconfirmed; previously allowed to finish on their own: 1; latest recorded deadline: 20:00:00/);
            assert.match(words, /1 stop on build-box asked by Emergency Stop, not confirmed/);
            assert.doesNotMatch(words, /21:30|\d+ sessions? on build-box/);
        };
        room.reads.shift()({ ...before, sessions: [] });
        await settle();
        staleWithdrawn(room.panic());  // merely the page event, after the earlier GET but before readback
        assert.equal(room.reads.length, 1, 'Panic paints without any read starting during its press');
        await room.failRead();
        staleWithdrawn(room.page.querySelector('.chat-page-note').textContent);
        room.clock.now += 2001;
        room.remote.update();
        room.reads.shift()({ ...before, sessions: [room.listed], panic: before.panic.slice(1) });
        await settle();
        assert.match(room.page.querySelector('.chat-page-note').textContent, /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.doesNotMatch(room.panic(), /build-box: Panic receipt unconfirmed/, 'the complete listing can retire the stale aggregate');
        assert.deepEqual(writes, [['inv-1', { policy: 'stop' }]], 'nothing was sent again');
    } finally {
        try { await room.close(); } finally { t.mock.timers.reset(); }
    }
});

test('a terminal permission POST without its record withdraws the Panic count before readback', async (t) => {
    const writes = [];
    const room = heldReadsRoom(t, { withPanic: true, session: { policy: 'finish_until', finish_until: at(21, 30), ends_at: at(21, 30) },
        permission: async (...args) => { writes.push(args); return { outcome: 'terminal' }; } });
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const before = { sessions: [room.listed], connections: [{ name: 'vps', owed_stops: { runs: 0, starts: 1 } }], panic: [
        { computer: 'vps', unconfirmed: 2, finishing: 1, latest_end: at(21, 30), ends_unknown: 0 },
        { computer: 'lab', unconfirmed: 1, finishing: 1, latest_end: at(20, 0), ends_unknown: 0 },
    ] };
    const banner = () => room.page.querySelector('.chat-page-note').textContent;
    const withdrawn = (words) => {
        assert.match(words, /build-box: Panic receipt unconfirmed; number of sessions and stop time unknown/);
        assert.match(words, /1 session on lab-gpu: Panic receipt unconfirmed; previously allowed to finish on their own: 1; latest recorded deadline: 20:00:00/);
        assert.match(words, /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.doesNotMatch(words, /21:30|[12] sessions? on build-box/);
    };
    try {
        room.remote.update(); room.reads.shift()(before); await settle();
        room.clock.now += 2001; room.remote.update(); // holds a pre-POST listing
        await room.press('stop'); await settle();
        assert.equal(room.reads.length, 2, 'the press sent its ordinary readback');
        withdrawn(room.panic());
        assert.equal(room.reads.length, 2, 'the immediate Panic display did not wait for or start a read');
        room.reads.shift()(before); await settle();
        assert.equal(room.runsOn().replace('build-box', '').trim(), '· ended there');
        assert.doesNotMatch(room.runsOn(), /cancelled|stopped|failed|21:30/, 'the outcome alone does not give an end cause or time');
        assert.equal(room.choice('stop'), null);
        withdrawn(banner());
        await room.failRead();
        withdrawn(banner());
        room.clock.now += 2001; room.remote.update();
        room.reads.shift()({ ...before, panic: before.panic.slice(1),
            sessions: [room.write({ state: 'terminal', ended: 'cancelled', ends_at: null })] });
        await settle();
        assert.match(room.runsOn(), /cancelled there/, 'an addressed listing can now name the cause');
        assert.doesNotMatch(room.panic(), /build-box: Panic receipt unconfirmed/);
        assert.match(banner(), /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.deepEqual(writes, [['inv-1', { policy: 'stop' }]]);
    } finally {
        try { await room.close(); } finally { t.mock.timers.reset(); }
    }
});

test('a permission HTTP 409 leaves only that computer’s Panic count and deadline unknown until fresh readback', async (t) => {
    const writes = [];
    const room = heldReadsRoom(t, { withPanic: true, runs: ['run-9', 'run-lab'],
        session: { policy: 'finish_until', finish_until: at(21, 30), ends_at: at(21, 30) },
        permission: async (...args) => {
            writes.push(args);
            throw Object.assign(new Error('Permission change refused'), { status: 409 });
        } });
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const lab = { ...room.listed, computer: 'lab', run_id: 'run-lab', invocation_id: 'inv-lab', finish_until: at(20, 0), ends_at: at(20, 0) };
    const before = { sessions: [room.listed, lab], connections: [{ name: 'vps', owed_stops: { runs: 0, starts: 1 } }], panic: [
        { computer: 'vps', unconfirmed: 2, finishing: 1, latest_end: at(21, 30), ends_unknown: 0 },
        { computer: 'lab', unconfirmed: 1, finishing: 1, latest_end: at(20, 0), ends_unknown: 0 },
    ] };
    const banner = () => room.page.querySelector('.chat-page-note').textContent;
    const withdrawn = (words) => {
        assert.match(words, /build-box: Panic receipt unconfirmed; number of sessions and stop time unknown/);
        assert.match(words, /1 session on lab-gpu: Panic receipt unconfirmed; previously allowed to finish on their own: 1; latest recorded deadline: 20:00:00/);
        assert.match(words, /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.doesNotMatch(words, /21:30|\d+ sessions? on build-box/);
    };
    try {
        room.remote.update(); room.reads.shift()(before); await settle();
        room.clock.now += 2001; room.remote.update(); // hold a listing begun before the press
        await room.press('stop'); await settle();
        assert.deepEqual(room.said(), ['Not applied: Permission change refused', 'danger']);
        assert.match(room.runsOn(), /Last confirmed deadline: 21:30:00/);
        const other = room.record.root.querySelector('[data-remote-session="inv-lab"]');
        assert.match(other.querySelector('dd').textContent, /stops no later than 20:00:00/);
        assert.equal(other.querySelector('[data-remote-policy="stop"]').disabled, false);
        assert.equal(room.reads.length, 2, 'only the earlier listing and ordinary POST readback');
        withdrawn(room.panic());
        assert.equal(room.reads.length, 2, 'the Panic banner paints without starting or waiting for a read');
        room.reads.shift()(before); await settle();
        withdrawn(banner());
        assert.doesNotMatch(room.runsOn(), /stops no later than|ended there/);
        await room.failRead();
        withdrawn(room.panic());
        room.clock.now += 2001; room.remote.update();
        room.reads.shift()({ ...before, sessions: [room.write({ state: 'terminal', ended: 'cancelled', ends_at: null }), lab],
            panic: before.panic.slice(1) });
        await settle();
        assert.match(room.runsOn(), /cancelled there/, 'only a current listing names the cause');
        assert.doesNotMatch(room.panic(), /build-box: Panic receipt unconfirmed/);
        assert.match(banner(), /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.deepEqual(writes, [['inv-1', { policy: 'stop' }]], 'the refused change was not retried');
    } finally {
        try { await room.close(); } finally { t.mock.timers.reset(); }
    }
});

test('a page-only Panic paints immediately; its next GET can show a later deadline without attesting to Stop', async (t) => {
    const env = setup(t);
    const { page, note } = roomPage(env);
    const record = cardWithRuns(page, ['run-9']);
    let reads = 0;
    const listing = { connections: [], sessions: [{ ...SESSION, files_waiting: [{ path: 'build.log', bytes: 48_000, reason: 'too large' }] }],
        panic: [{ computer: 'vps', unconfirmed: 1, finishing: 0, latest_end: at(18, 53), ends_unknown: 0 }],
        places: [{ run_id: 'run-9', computer: 'vps' }] };
    const restored = { ...SESSION, invocation_id: 'inv-restored', run_id: 'run-restored', files_waiting: [] };
    const after = { ...listing, sessions: [{ ...listing.sessions[0], record_revision: 2, ends_at: at(19, 12) }, restored],
        connections: [{ name: 'vps', owed_stops: { runs: 1, starts: 0 } }],
        panic: [{ ...listing.panic[0], unconfirmed: 2 }] };
    const older = Promise.withResolvers(), followUp = Promise.withResolvers();
    const replies = [listing, older.promise, followUp.promise, after];
    const pressed = [];
    const api = { engineConnections: () => replies[reads++],
        remoteSessionReleaseCopy: async () => ({ released: 1 }),
        remoteSessionPermission: async (id) => { pressed.push(id); return { view: { policy: 'finish_until' } }; } };
    const win = new NodeStub('window');
    const records = new Map([['card', record]]);
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval', 'Date'], now: at(18, 40) * 1000 });
    const remote = createRemoteSessions({ page, records, latest: () => STATE, api, win, ask: async ({ body }) => {
        assert.match(body, /were not copied back will be lost/);
        return true;
    } });
    try {
        remote.update();
        await settle();
        assert.equal(record.footEl.querySelector('.remote-session-line'), null, 'a session that answers needs no line');
        await page.fire('click', { target: record.root.querySelector('[data-remote-release]') });  // hold its read through Panic
        await settle();
        assert.equal(reads, 2);
        win.dispatchEvent({ type: 'ouro:panic' });
        assert.match(record.footEl.querySelector('.remote-session-line').textContent, /Panic receipt unconfirmed.*Last confirmed deadline: 18:53/s);
        assert.match(record.root.querySelector('[data-remote-result]').textContent, /Panic pressed; receipt unconfirmed/);
        assert.match(record.footEl.textContent, CONTINUING_COST);
        assert.doesNotMatch(record.footEl.textContent, /Stop asked|nothing lengthens/);
        assert.match(note.textContent, /1 session on build-box: Panic receipt unconfirmed; latest recorded deadline: 18:53:00/);
        assert.equal(record.root.querySelector('[data-remote-policy="finish_until"]').disabled, true, 'the gesture is withdrawn on this page');
        const newCard = cardWithRuns(page, [restored.run_id]);
        records.set('restored', newCard);
        remote.update();
        assert.equal(reads, 2, 'the immediate paint did not need a new read');
        t.mock.timers.tick(1500);
        assert.equal(reads, 3, 'the read after Panic starts before the older one answers');
        followUp.resolve(after);
        await settle();
        assert.match(note.textContent, /1 stop on build-box asked by Emergency Stop, not confirmed/);
        assert.doesNotMatch(note.textContent, /2 sessions/);
        assert.match(record.footEl.textContent, /Panic receipt unconfirmed.*Last confirmed deadline: 19:12/s,
            'the ledger count names no run, while this one’s recorded deadline can still move');
        assert.equal(record.root.querySelector('[data-remote-policy="finish_until"]').disabled, true);
        assert.equal(newCard.footEl.querySelector('.remote-session-line'), null);
        const finish = newCard.root.querySelector('[data-remote-policy="finish_until"]');
        assert.ok(finish && !finish.disabled);
        await page.fire('click', { target: finish });
        await settle();
        assert.deepEqual(pressed, ['inv-restored'], 'the new session has its own working controls');
    } finally {
        remote.destroy();
        older.resolve(listing);
        followUp.resolve(after);
        try { await settle(); } finally { t.mock.timers.reset(); }
    }
});

for (const postFirst of [false, true]) {
    test(`Panic paints before a permission reply and keeps fresh stop facts (${postFirst ? 'POST before its GET' : 'GET before the POST reply'})`, async (t) => {
        const env = setup(t);
        t.mock.timers.enable({ apis: ['setTimeout', 'setInterval', 'Date'], now: at(18, 40) * 1000 });
        const { page, note } = roomPage(env);
        const record = cardWithRuns(page, ['run-9']);
        const previousEnd = postFirst ? at(20, 53) : SESSION.ends_at;
        const session = { ...SESSION, ends_at: previousEnd, files_waiting: [], record_revision: 1,
            ...(postFirst ? { policy: 'finish_until', finish_until: at(20, 52) + 30 } : {}) };
        const body = postFirst ? { policy: 'stop' } : { policy: 'finish_until', finish_until: at(21, 0) };
        const listing = (row, owed = 0) => ({ sessions: [row], connections: [{ name: 'vps', owed_stops: { runs: owed, starts: 0 } }],
            places: [{ run_id: session.run_id, invocation_id: session.invocation_id, computer: session.computer, returned: null }] });
        const before = { ...listing(session), panic: [{ computer: 'vps', unconfirmed: 1, finishing: Number(postFirst), latest_end: previousEnd, ends_unknown: 0 }] };
        const terminal = listing({ ...session, ended: 'cancelled', state: 'terminal', stop_requested: true, ends_at: null, confirmed: false });
        const after = postFirst ? listing({ ...session, policy: 'stop', finish_until: null, stop_owed: true, ends_at: at(18, 57), record_revision: 3 }, 1) : terminal;
        const ack = { outcome: 'set', view: { finish_until: null, ...body, ends_at: postFirst ? at(18, 56) : at(20, 59) + 30,
            confirmed: true, ended: '', state: 'running', stop_owed: false, stop_requested: false, record_revision: 2 } };
        const stale = Promise.withResolvers(), fresh = Promise.withResolvers(), permission = Promise.withResolvers(), readback = Promise.withResolvers();
        const replies = [before, stale.promise, fresh.promise, readback.promise];
        const writes = [];
        let reads = 0;
        const api = { engineConnections: () => replies[reads++],
            remoteSessionPermission: (id, value) => { writes.push([id, value]); return permission.promise; } };
        const remote = createRemoteSessions({ page, records: new Map([['card', record]]), latest: () => STATE, api, win: env.window });
        const choice = () => record.root.querySelector(`[data-remote-policy="${body.policy}"]`);
        const runsOn = () => record.root.querySelector('.remote-session-facts')?.querySelector('dd')?.textContent ?? '';
        const stopped = () => {
            assert.match(runsOn(), /cancelled there/);
            assert.equal(record.root.querySelector('[data-remote-policy]'), null);
            assert.equal(note.querySelector('.remote-outage'), null);
        };
        const current = () => {
            if (!postFirst) return stopped();
            assert.match(runsOn(), /Last confirmed deadline: 18:57:00/, 'the GET carries a newer deadline together with Stop');
            assert.match(note.textContent, /1 stop on build-box asked by Emergency Stop, not confirmed/);
            assert.equal(choice().disabled, true);
        };
        try {
            remote.update(); await settle();
            assert.match(runsOn(), /stops no later than (18|20):53:00/);
            await page.fire('click', { target: choice(), detail: 0 });
            assert.deepEqual(writes, [['inv-1', body]]);
            assert.match(runsOn(), /deadline not confirmed yet/);
            t.mock.timers.tick(30_000);  // the poll starts a pre-Panic GET and keeps it pending
            assert.equal(reads, 2);
            env.window.dispatchEvent({ type: 'ouro:panic' });  // only the view's synthetic event
            assert.match(note.textContent, /Panic receipt unconfirmed; when the last stops is not confirmed yet/);
            assert.doesNotMatch(note.textContent, /18:53|20:53|21:00|allowed to finish/);
            assert.match(record.footEl.textContent, /Panic receipt unconfirmed.*its end is not confirmed yet/s);
            assert.equal(choice().disabled, true);

            t.mock.timers.tick(1500);
            assert.equal(reads, 3, 'the Panic read starts with both older requests unresolved');
            if (postFirst) {
                permission.resolve(ack); await settle();
                assert.match(runsOn(), /deadline not confirmed yet/, 'the pre-Panic write reply cannot announce an end');
            }
            fresh.resolve(after); await settle(); current();
            stale.resolve(before); await settle(); current();
            if (!postFirst) {
                permission.resolve(ack); await settle(); stopped();  // its readback is still pending
            }
            readback.resolve(terminal); await settle(); stopped();
        } finally {
            remote.destroy();
            stale.resolve(before); fresh.resolve(after); readback.resolve(terminal); permission.resolve({ outcome: 'stopping' });
            await settle();
            t.mock.timers.reset();
        }
    });
}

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

test('a reconnect batch that misses the session preserves its last deadline and press note', async (t) => {
    const env = setup(t);
    const { page } = roomPage(env);
    const ids = Array.from({ length: 127 }, (_, i) => `run-peer-${i}`);
    const card = cardWithRuns(page, [...ids, SESSION.run_id]);
    const session = { ...SESSION, record_revision: 1, files_waiting: [] };
    const peer = { ...session, invocation_id: 'inv-peer', run_id: ids[0], computer: 'lab' };
    const readback = { state: 'no_changes', changed_files: 0, ignored: 0, evidence_files: 0, at: at(18, 43) };
    const ended = { ...session, ended: 'completed', state: 'terminal', ends_at: null, record_revision: 2 };
    const events = new EventTarget(), permission = Promise.withResolvers();
    const ws = { on(name, fn) { events.addEventListener(name, fn); return () => events.removeEventListener(name, fn); } };
    t.mock.method(Date, 'now', () => at(18, 40) * 1000);
    const asked = [];
    const api = {
        engineConnections: async ({ runs }) => {
            asked.push(runs);
            const rows = asked.length === 1 ? [session, peer] : asked.length === 2 ? [{ ...peer, ends_at: at(19, 12) }] : [ended, peer];
            return { sessions: rows, places: runs.map(run_id => {
                const row = rows.find(item => item.run_id === run_id);
                return row ? { run_id, computer: row.computer, invocation_id: row.invocation_id, returned: row === ended ? readback : null }
                    : { run_id, computer: '' };
            }) };
        },
        remoteSessionPermission: () => permission.promise,
        engineConnectionCheck: async () => ({ ok: true }),
    };
    const remote = createRemoteSessions({ page, records: new Map([['card', card]]), latest: () => STATE, api, ws, win: null });
    const facts = (key = session.invocation_id) => card.root.querySelectorAll('.remote-session-facts').find(node => node.dataset.remoteSession === key);
    try {
        remote.update(); await settle();
        assert.ok(asked[0].includes(session.run_id));
        assert.match(facts().textContent, /stops no later than 18:53:00/);
        await page.fire('click', { target: facts().querySelector('[data-remote-policy="finish_until"]') });
        events.dispatchEvent(new Event('close'));
        events.dispatchEvent(new Event('open'));
        permission.resolve({ outcome: 'unreachable' }); await settle();
        assert.deepEqual(asked.map(batch => batch.length), [64, 64]);
        assert.ok(!asked[1].includes(session.run_id) && asked[1].includes(peer.run_id));
        assert.match(facts().textContent, /Last confirmed deadline: 18:53:00/);
        assert.doesNotMatch(facts().textContent, /stops no later than|Permission ends at/);
        assert.match(facts().querySelector('[data-remote-result]').textContent, /its computer did not answer; the next read says/);
        assert.match(facts(peer.invocation_id).textContent, /stops no later than 19:12:00/, 'the session observed by that batch does become current');
        await page.fire('click', { target: card.footEl.querySelector('[data-remote-check="vps"]') });
        await settle();
        assert.equal(asked.length, 3);
        assert.ok(asked[2].includes(session.run_id));
        assert.match(facts().textContent, /ended there.*came back.*0 changed files/s);
        assert.equal(facts().querySelector('[data-remote-result]'), null);
        assert.equal(card.footEl.querySelector('[data-remote-check="vps"]'), null);
    } finally { remote.destroy(); permission.resolve({ outcome: 'unreachable' }); await settle(); }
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

/* ---- The page's one read: one timer while a room is mounted; only a complete answer replaces the session facts ----- */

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
    const session = (silent) => ({ ...SESSION, ends_at: stand.end, files_waiting: [], unreachable_since: silent ? at(18, 38) : null });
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
        end: SESSION.ends_at,
        get reads() { return reads; },
        get timers() { return armed.size; },
        reply(next) { kind = next; },
        hold() { let release; held = { promise: new Promise((resolve) => { release = resolve; }) }; stand.release = release; },
        room({ ws } = {}) {
            const { page, note } = roomPage(env);
            const card = cardWithRuns(page, ['run-9']);
            const view = createRemoteSessions({ page, records: new Map([['card', card]]), latest: () => stand.state, api, win: stand.win, ws });
            rooms.push(view);
            view.update();
            return { view, page, line: () => note.textContent, card: () => card.root.textContent };
        },
        async tick() { for (const fn of [...armed.values()]) fn(); await settle(); await settle(); },
        settle: async () => { await settle(); await settle(); },
        close() {
            for (const view of rooms.splice(0)) view.destroy();
            stand.release?.();
            stand.release = undefined;
            held = null;
        },
    };
    t.after(() => stand.close());
    return stand;
}

async function withPanicFollowUp(t, run) {
    const s = pollStand(t);
    t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: at(18, 40) * 1000 });
    try {
        await run(s, async () => {
            t.mock.timers.tick(1500);  // only the post-press read, not a wall-clock sleep
            await s.settle();
        });
    } finally {
        s.close();
        try { await s.settle(); } finally { t.mock.timers.reset(); }
    }
}
const OWED_LINE = /1 stop on gone asked by Emergency Stop, not confirmed/;
const SILENT = /No answer since 18:38/;

test('a failed or incomplete session listing qualifies the deadline until a complete listing shows the new one', async (t) => {
    const s = pollStand(t);
    const main = s.room();
    await s.settle();
    assert.match(main.card(), /stops no later than 18:53:00/);
    s.reply('fail');
    await s.tick();
    assert.match(main.card(), /Last confirmed deadline: 18:53:00/);
    assert.match(main.card(), /Could not refresh session status/);
    assert.doesNotMatch(main.card(), /stops no later than|Permission ends at/);
    s.end = at(19, 12);
    s.reply('unread');
    await s.tick();
    assert.match(main.card(), /Last confirmed deadline: 18:53:00/);
    assert.doesNotMatch(main.card(), /19:12/);
    s.reply('clean');
    await s.tick();
    assert.match(main.card(), /stops no later than 19:12:00/);
    assert.doesNotMatch(main.card(), /Last confirmed deadline|Could not refresh session status/);
    assert.equal(s.reads, 4, 'no additional reads on failures or recovery');
});

test('socket close makes the last deadline historical across rooms; reopen and a pre-close reply do not confirm it', async (t) => {
    const s = pollStand(t);
    const events = new EventTarget();
    let connected = true, listeners = 0;
    const ws = { isConnected: () => connected, on(event, fn) {
        listeners += 1;
        events.addEventListener(event, fn);
        return () => { listeners -= 1; events.removeEventListener(event, fn); };
    } };
    const main = s.room({ ws }), project = s.room({ ws });
    await s.settle();
    for (const room of [main, project]) assert.match(room.card(), /stops no later than 18:53:00/);
    assert.equal(listeners, 1);
    s.hold();
    const inFlight = s.tick();
    const before = s.reads;
    const last = () => {
        for (const room of [main, project]) {
            assert.match(room.card(), /Last confirmed deadline: 18:53:00/);
            assert.doesNotMatch(room.card(), /stops no later than|Permission ends at/);
        }
        assert.equal(s.reads, before);
    };
    connected = false;
    events.dispatchEvent(new Event('close'));
    last();
    connected = true;
    events.dispatchEvent(new Event('open'));
    s.release();
    await inFlight;
    last();
    s.end = at(19, 12);
    await s.tick();
    for (const room of [main, project]) assert.match(room.card(), /stops no later than 19:12:00/);
    assert.equal(s.reads, before + 1);
    main.view.destroy();
    assert.equal(listeners, 1);
    project.view.destroy();
    assert.equal(listeners, 0);
    assert.equal(s.timers, 0);
});

test('mounting with an already closed socket does not present a cached deadline as current', async (t) => {
    t.mock.method(Date, 'now', () => at(18, 40) * 1000);
    const s = pollStand(t);
    const first = s.room();
    await s.settle();
    assert.match(first.card(), /stops no later than 18:53:00/);
    first.view.destroy();
    const second = s.room({ ws: { isConnected: () => false } });
    assert.match(second.card(), /Last confirmed deadline: 18:53:00/);
    assert.doesNotMatch(second.card(), /stops no later than|Permission ends at/);
    assert.equal(s.reads, 1, 'the room paints without waiting for a new listing');
});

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

test('Emergency Stop pressed during a read in flight keeps the known line through a failed follow-up', (t) => withPanicFollowUp(t, async (s, followUp) => {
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
    const before = s.reads;
    await followUp();
    assert.equal(s.reads, before + 1, 'the failed follow-up was actually attempted');
    assert.match(main.line(), OWED_LINE, 'a failed follow-up changes nothing');
}));

test('a late answer to an older read never replaces a newer complete one', (t) => withPanicFollowUp(t, async (s, followUp) => {
    s.reply('owed');
    const main = s.room();
    await s.settle();
    s.hold();
    const older = s.tick();  // asked first, answered last: it will say the stop is still owed
    s.reply('clean');
    s.win.dispatchEvent(new Event('ouro:panic'));  // Panic reads anew past the read in flight, 1.5 s later
    await followUp();
    assert.doesNotMatch(main.line(), OWED_LINE, 'the newer complete answer cleared the debt');
    s.reply('owed');
    s.release();
    await older;
    await s.settle();
    assert.doesNotMatch(main.line(), OWED_LINE, 'the older answer is not adopted over it');
}));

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

test('this computer\'s name comes only with the newest complete answer', (t) => withPanicFollowUp(t, async (s, followUp) => {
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
    await followUp();
    assert.equal(computersModule.MAC_NAME, 'Mac D');
    s.release();
    await older;
    await s.settle();
    assert.equal(computersModule.MAC_NAME, 'Mac D', 'a stale complete reply names nothing over a newer one');
}));

test('a mounting room paints the computers\' labels at once; a Panic after the last room closed reads nothing', (t) => withPanicFollowUp(t, async (s, followUp) => {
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
    await followUp();
    assert.equal(s.reads, before, 'the Panic read waits for no room');
}));

test('a computer\'s name, an account and a model are never asked of the translator on an agent\'s Engine and Account; the words around them are', (t) => {
    adoptThisComputer('Quill Mac');
    t.after(() => adoptThisComputer('MacBook Pro'));
    const engine = (name, label, extra = {}) => ({ name, label, enabled: true, trusted: true, ...extra });
    const computers = { new_sessions: 'q1', agents: {}, engines: [engine('q1', 'Quill box'), engine('q2', 'Settings'), engine('q3', 'Quill lab', { trusted: false })] };
    const row = { subagent_id: 'r1', route: { kind: 'agent_session', target_id: 'codex=gpt-6', credential_profile_id: 'quill-work' } };
    const legacy = { ...row, route: { ...row.route, engine: 'q1' } };
    const field = (label, control) => `<label>${label} ${control}</label>`;
    const remote = (state, extra = {}) => [{ name: 'q1', state, ...extra }];
    const { page, asked } = overlaid(() => computerFieldHtml({ ...row, _uiComputer: 'gone-quill' }, computers, 1, field)
        + [row, legacy].map((each) => awayAccountHtml(each, computers, 1, field)).join('')
        + [undefined, [], remote('offline'), remote('connected', { harnesses: ['codex'] })].map((list) => awayModels(row, computers, list, { session: true, harness: 'codex', label: 'Codex' }).noteHtml).join('')
        + [computersLead(), mainFallbackWords('Quill box', ['openai::quill-1']), mainFallbackWords('Quill box', [])].map((line) => `<p>${line}</p>`).join(''));
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    const options = page.querySelectorAll('option').map((option) => option.textContent);
    assert.deepEqual(options.slice(0, 5), ['As in Settings · Quill box', 'This computer', 'Quill box', 'Settings', 'Quill lab · needs your trust'], 'an engine may be called Settings');
    for (const key of ['As in Settings · {engine}', 'This computer', '{engine} · needs your trust', '{engine} · no longer saved', 'automatic on {engine}', '{account} on {engine}',
        '{account} stays chosen for This computer; on {engine} a session takes its automatic account.', '{engine} lists nothing: it is not trusted, switched off or no longer saved.',
        "If {computer} is unreachable, Main's next turn is refused (no fallback models set)."]) assert.ok(asked.includes(key), `${key} is asked for`);
    assert.ok(asked.some((key) => key.endsWith('Ouroboros calls them from {computer}.')));
});
