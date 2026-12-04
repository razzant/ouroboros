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
    pressWords, sessionLine, sessionRows, sizeWords, stillToComeWords,
} from '../modules/remote_sessions.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';

// The host's whole listing (gateway/engine_connections.py _listing): every member, its stop ledger read. The scenes
// below give only what they are about; `raw` answers (a failed or malformed listing) go through as they are.
const whole = new WeakMap();
function wholeListing(api) {
    if (!api?.engineConnections || api.raw) return api;
    if (!whole.has(api)) {
        whole.set(api, { ...api, engineConnections: async (...args) => {
            const body = await api.engineConnections(...args);
            return body && typeof body === 'object'
                ? { stop_ledger_read: true, connections: [], sessions: [], panic: [], places: [], ...body } : body;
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

const SESSION = { invocation_id: 'inv-1', run_id: 'run-9', computer: 'vps', policy: 'stop', finish_until: null, period_sec: 900,
    ends_at: at(18, 53), boundary: 'cgroup', change: null, confirmed: true, ended: '', unreachable_since: null, engine_not_running: false, stop_owed: false,
    started_by: 'install-a1', started_here: true, state: 'running', returned: null,
    sent: { files: 2318, bytes: 41_000_000, inputs: 0, instructions_bytes: 12_000, at: at(18, 32) },
    files_waiting: [{ path: 'build.log', bytes: 48_000, reason: 'too large' }] };

test('a session\'s words are conditional: no later than, not confirmed yet, the engine\'s own promise', () => {
    assert.equal(hhmm(at(18, 53)), '18:53');
    assert.equal(hhmm(null), '');
    assert.equal(endWords(SESSION, 'build-box'), 'permission ends at 18:53; if the build-box engine is running, it stops this work');
    assert.equal(endWords({ ...SESSION, confirmed: false, ends_at: null }, 'build-box'), 'its end is not confirmed yet');
    assert.equal(endWords({ ...SESSION, engine_not_running: true }, 'build-box'),
        'engine not running on build-box — work there may continue, not confirmed');
    assert.equal(sessionLine(SESSION, 'build-box'), null, 'a session that answers needs no line');
    assert.deepEqual(sessionLine({ ...SESSION, stop_owed: true }, 'build-box'),
        { chip: 'Stop asked, not confirmed', check: true, text: 'permission ends at 18:53; if the build-box engine is running, it stops this work' });
    assert.match(sessionLine({ ...SESSION, unreachable_since: at(18, 38) }, 'build-box').text, /^No answer since 18:38 · permission ends at 18:53/);
    assert.equal(sessionLine({ ...SESSION, ended: 'expired', stop_owed: true }, 'build-box'), null, 'an ended session claims nothing more');
    const rows = sessionRows(SESSION, { computers: computersOf(STATE), nowMs: at(18, 40) * 1000 });
    assert.deepEqual(rows.map(([label]) => label),
        ['Runs on', 'If MacBook Pro goes silent', 'Sent', 'Still to come', 'Started by', 'Files']);
    assert.equal(rows[2][1], 'A copy of the project folder (2,318 files, 41 MB), the task&#39;s instructions with the memory '
        + 'they carry (12 KB) · 18:32');
    assert.equal(rows[3][1], 'Its changed files and outputs, when it ends; 1 file still on build-box (below)');
    assert.match(rows[4][1], /Ouroboros on MacBook Pro · 18:32/);
    assert.match(rows[0][1], /build-box.* · stops no later than 18:53:00$/s);
    assert.match(sessionRows({ ...SESSION, confirmed: false, ends_at: null })[0][1], /deadline not confirmed yet$/);
    assert.match(rows[1][1], /aria-checked="true" data-remote-policy="stop">Stop after 15 min</);
    assert.match(rows[1][1], /data-remote-policy="finish_until" data-until="\d+">Finish on its own until 21:00</);
    assert.ok(rows[1][1].includes(APPLIES_NOW));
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
    assert.match(line.text, /^Renewal not accepted there \(run_deadline_frozen\) · permission ends at \d\d:\d\d; if the build-box engine is running, it stops this work$/);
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
    assert.equal(endWords({ ...SESSION, boundary: 'marker' }, 'build-box'), 'permission ends at 18:53; the build-box engine then '
        + 'stops only its marked processes, and work started through other services may go on');
    assert.equal(endWords({ ...SESSION, boundary: '' }, 'build-box'),
        'permission ends at 18:53; whether the build-box engine then stops all of this work is not confirmed');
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
        text: 'permission ends at 18:53; if the build-box engine is running, it stops this work' });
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

/* ---- The page's one read: retired only on complete evidence that nothing is left, read after the last change ------ */

// A page with rooms, the page's state bodies and a listing the scene answers as it says: `reply(kind)` sets what the
// next reads get: 'clean' (complete, nothing owed), 'owed' (complete, one run-id-less start owed on a removed computer),
// 'fail' (the read throws), 'malformed' (members missing), 'unread' (the stop ledger could not be read); `hold()` keeps
// the next read open until `release()`.
function pollStand(t) {
    const env = setup(t);
    const armed = new Map();
    let serial = 0;
    const realSet = globalThis.setInterval, realClear = globalThis.clearInterval;
    globalThis.setInterval = (fn, ms) => { const id = ++serial; if (ms === 30_000) armed.set(id, fn); return id; };
    globalThis.clearInterval = (id) => { armed.delete(id); };
    t.after(() => { globalThis.setInterval = realSet; globalThis.clearInterval = realClear; });
    const snapshots = createStateSnapshotSequencer(() => {});
    let kind = 'clean', held = null, reads = 0;
    const body = (owed) => ({ stop_ledger_read: true, sessions: [], places: [], panic: [], this_computer: 'MacBook Pro',
        connections: owed ? [{ name: 'vps', label: 'vps', removed: true, observation: { state: 'removed' }, owed_stops: { runs: 0, starts: 1 } }] : [] });
    const answer = (now) => {
        if (now === 'fail') throw new Error('offline');
        if (now === 'malformed') return { sessions: [], connections: [] };
        if (now === 'unread') return { ...body(false), stop_ledger_read: false };
        return body(now === 'owed');
    };
    const api = { raw: true, engineConnections: () => {
        reads += 1;
        const now = kind;
        if (held) { const gate = held; held = null; return gate.promise.then(() => answer(now)); }
        return Promise.resolve().then(() => answer(now));
    } };
    const rooms = [];
    const stand = {
        win: new EventTarget(),  // the page's window: Panic is said on it (ouro:panic)
        get reads() { return reads; },
        get timers() { return armed.size; },
        reply(next) { kind = next; },
        hold() { let release; held = { promise: new Promise((resolve) => { release = resolve; }) }; stand.release = release; },
        state(engines) { snapshots.apply(snapshots.begin(), engines === undefined ? { computers: { ...STATE.computers, engines: undefined } }
            : { computers: { ...STATE.computers, engines } }); },
        retire() { snapshots.retire(); },
        room(records = new Map()) {
            const { page, note } = roomPage(env);
            const view = createRemoteSessions({ page, records, latest: snapshots.latest, watch: snapshots.watch, api, win: stand.win });
            rooms.push(view);
            view.update();
            return { view, page, line: () => note.textContent };
        },
        async tick() { for (const fn of [...armed.values()]) fn(); await settle(); await settle(); },
        settle: async () => { await settle(); await settle(); },
        close() { for (const view of rooms.splice(0)) view.destroy(); },
    };
    t.after(() => stand.close());
    return stand;
}
const SAVED = [{ name: 'vps', label: 'build-box', enabled: true, trusted: true }];
const OWED_LINE = /1 stop on (vps|build-box) asked by Emergency Stop, not confirmed/;  // its label while saved, its name once removed

test('the read retires on an empty list and a complete clean listing after it; a closed page keeps no timer', async (t) => {
    const s = pollStand(t);
    s.state([]);
    s.room();
    await s.settle();
    assert.equal(s.reads, 1, 'the mount is a change: it is asked once at once');
    assert.equal(s.timers, 0, 'nothing saved, nothing owed, nothing waiting, read after the change: retired');
    s.room();
    await s.settle();
    assert.equal([s.reads, s.timers].join(), '2,0', 'a room mounting asks again, then retires again');
    s.state(SAVED);
    assert.equal(s.timers, 1, 'a computer saved keeps the half-minute read');
    s.close();
    assert.equal(s.timers, 0, 'the last room closed releases it');
});

test('no state body, or one whose list is not an array, is unknown: the read stays and nothing is retired', async (t) => {
    const s = pollStand(t);
    s.room();
    await s.settle();
    assert.equal(s.timers, 1, 'no body yet: unknown, armed');
    for (const engines of [undefined, null, 'vps', {}]) {
        if (engines === undefined) s.state(undefined); else s.state(engines);
        await s.settle();
        assert.equal(s.timers, 1, `engines ${JSON.stringify(engines)}: still unknown`);
    }
    s.state([]);
    await s.settle();
    assert.equal(s.timers, 0, 'an explicit empty list and a clean listing after it retire it');
});

for (const order of ['empty before the listing', 'empty after the listing']) {
    test(`a stop owed on the last removed computer keeps its line and the read until a complete answer settles it (${order})`, async (t) => {
        const s = pollStand(t);
        s.state(SAVED);
        s.reply('owed');
        if (order === 'empty before the listing') s.hold();
        const main = s.room();
        if (order === 'empty before the listing') { s.state([]); s.release(); }
        await s.settle();
        if (order === 'empty after the listing') { s.state([]); await s.settle(); }
        assert.match(main.line(), OWED_LINE);
        assert.equal(s.timers, 1);
        await s.tick();
        assert.match(main.line(), OWED_LINE, 'still owed: said, and read again');
        assert.equal(s.timers, 1);
        s.reply('clean');
        await s.tick();
        assert.doesNotMatch(main.line(), OWED_LINE, 'settled by a complete answer');
        assert.equal(s.timers, 0);
    });
}

for (const failure of ['fail', 'malformed', 'unread']) {
    test(`a ${failure} listing keeps a known owed stop, its line and the read; recovery settles it`, async (t) => {
        const s = pollStand(t);
        s.state([]);
        s.reply('owed');
        const main = s.room();
        await s.settle();
        assert.match(main.line(), OWED_LINE);
        s.reply(failure);
        await s.tick();
        await s.tick();
        assert.match(main.line(), OWED_LINE, 'unknown is not settled: the line stays');
        assert.equal(s.timers, 1, 'and so does the read, at its own cadence');
        s.reply('owed');
        await s.tick();
        assert.match(main.line(), OWED_LINE);
        s.reply('clean');
        await s.tick();
        assert.doesNotMatch(main.line(), OWED_LINE);
        assert.equal(s.timers, 0);
    });
}

test('a clean listing begun before the last computer was removed cannot retire the read; the next one finds the owed stop', async (t) => {
    const s = pollStand(t);
    s.state(SAVED);
    s.reply('clean');
    s.hold();  // a listing on its way, begun before the removal
    const main = s.room();
    s.reply('owed');  // the removal leaves a stop owed there: any read begun from now on says so
    s.state([]);  // the removal arrives before that listing does
    s.release();
    await s.settle();
    assert.equal(s.timers, 1, 'the older clean answer settles nothing');
    await s.tick();
    assert.match(main.line(), OWED_LINE, 'a read begun after the removal shows the stop owed');
    assert.equal(s.timers, 1);
});

test('the last computer removed with nothing owed retires the read only after a listing begun after the removal', async (t) => {
    const s = pollStand(t);
    s.state(SAVED);
    s.room();
    await s.settle();
    const before = s.reads;
    assert.equal(s.timers, 1);
    s.state([]);
    await s.settle();
    assert.ok(s.reads > before, 'the removal is asked about');
    assert.equal(s.timers, 0);
});

test('an Emergency Stop request or a card run starting to wait undoes earlier "nothing left"', async (t) => {
    const s = pollStand(t);
    s.state([]);
    const records = new Map();
    const main = s.room(records);
    await s.settle();
    assert.equal(s.timers, 0);
    s.win.dispatchEvent(new Event('ouro:panic'));  // Emergency Stop pressed on this page
    assert.equal(s.timers, 1, 'a Panic request keeps the read until a listing after it settles');
    await new Promise((resolve) => setTimeout(resolve, 1600));  // its own read, 1.5 s later
    await s.settle();
    assert.equal(s.timers, 0, 'settled by a clean listing begun after the request');
    s.reply('fail');  // what is asked next cannot be read
    const { page } = roomPage(setup(t));
    records.set('card', cardWithRuns(page, ['run-1']));
    main.view.update();
    await s.settle();
    assert.equal(s.timers, 1, 'a run waiting for its place keeps the read');
    s.reply('clean');
    records.clear();
    main.view.update();
    await s.tick();
    assert.equal(s.timers, 0);
});

test('a Main away (Settings open) hears the removal: no empty read is kept alive, no owed stop is lost', async (t) => {
    const s = pollStand(t);
    s.state(SAVED);
    const main = s.room();  // then Main is left: never updated again in this scene
    await s.settle();
    s.state([]);  // removed in Settings
    await s.settle();
    assert.equal(s.timers, 0, 'nothing owed: the read retires without Main being shown');
    s.state(SAVED);
    await s.settle();
    s.reply('owed');
    s.state([]);
    await s.settle();
    assert.match(main.line(), OWED_LINE, 'owed: its line stays');
    assert.equal(s.timers, 1, 'and the read with it');
});
