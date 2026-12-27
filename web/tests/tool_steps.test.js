// The last two steps on a helper's own card: which calls are steps, how each is said, and where they come from (tool_steps.js).
import assert from 'node:assert/strict';
import test from 'node:test';

import { clearHelperFaceState, noteStep, readSteps, stepsOf, toolCallDetail } from '../modules/tool_steps.js';
import { at, helperRoom, lineage, member } from './helpers/helper_room.js';

const call = (tool, args, extra = {}) => ({ type: 'tool_call', task_id: 'kid', tool, args, is_error: false, status: 'ok', ...extra });
const words = (steps) => steps.map((step) => step.text);
const kid = (extra = {}) => ({ groupId: 'kid', isSubagent: true, items: [], root: { dataset: { mapPlace: 'plate' } }, ...extra });

test('each tool Ouroboros has says its step in words, a file by its name and its whole path to a screen reader', () => {
    const said = (...given) => toolCallDetail(call(...given));
    assert.deepEqual(said('read_file', { path: 'ouroboros/deep/queue.py' }), { text: 'Read queue.py', label: 'Read ouroboros/deep/queue.py' });
    assert.deepEqual(said('edit_text', { path: 'C:\\work\\queue.py' }), { text: 'Edited queue.py', label: 'Edited C:\\work\\queue.py' });
    assert.equal(said('write_file', { path: 'notes.md' }).text, 'Wrote notes.md');
    assert.equal(said('list_files', { path: 'web/modules/' }).text, 'Listed modules');
    assert.equal(said('list_files', {}).text, 'Listed files');
    assert.equal(said('search_code', { query: 'requeue' }, { result_preview: 'Found 9 matches in . (40 files searched)\na.py:1: x' }).text, 'Searched for "requeue", 9 matches');
    assert.equal(said('search_code', { query: 'requeue' }, { result_preview: 'Found 1 match in . (40 files searched)' }).text, 'Searched for "requeue", 1 match');
    assert.equal(said('search_code', { query: 'zzz' }, { result_preview: 'No matches found for literal `zzz` in .' }).text, 'Searched for "zzz", 0 matches');
    assert.equal(said('web_search', { query: 'sqlite wal' }).text, 'Searched the web for "sqlite wal"');
    assert.equal(said('run_command', { cmd: ['npm', 'run', 'a b'] }).text, 'Ran npm run "a b"');
    assert.equal(said('run_command', { cmd: 'npm test' }, { exit_code: 0 }).text, 'Ran npm test');
    assert.equal(said('run_script', { script: 'print(1)' }).text, 'Ran a script');
    // A failure is said by its exit code, whatever the host calls the ending.
    assert.equal(said('run_command', { cmd: 'npm test' }, { is_error: true, status: 'non_zero_exit', exit_code: 2 }).text, 'Ran npm test, exit 2');
    assert.equal(said('verify_and_record', { check: ['pytest', '-q'] }, { exit_code: 1 }).text, 'Ran pytest -q, exit 1');
});

test('a call that has not ended, was refused or failed without an exit code is no step, nor is a tool this page does not know', () => {
    const good = call('read_file', { path: 'a/queue.py' });
    assert.ok(toolCallDetail(good) && toolCallDetail({ ...good, type: 'tool_call_finished' }), 'the same call, ended');
    for (const extra of [{ type: 'tool_call_started' }, { type: 'tool_call_timeout' }, { status: 'refused', is_error: true }, { status: 'blocked', is_error: true },
        { status: 'interrupted' }, { is_error: true, status: 'error' }, { tool_result_meta: { refused_step: true } }, { invocation_not_started: true }, { tool: 'delegate_wait' }]) {
        assert.equal(toolCallDetail({ ...good, ...extra }), null, JSON.stringify(extra));
    }
    assert.equal(toolCallDetail(call('verify_and_record', { check: 'I read it through' })), null, 'a check in words runs nothing');
    assert.equal(toolCallDetail(call('edit_text', {})), null, 'a call that names no file');
});

test('the two newest stand, the newest last, by their own time and once each; another task\'s call is not this helper\'s', () => {
    const record = kid();
    const note = (path, second, extra) => noteStep(record, { ...call('read_file', { path }), ts: at(second), invocation_id: `i-${path}-${second}`, ...extra });
    note('b.py', 2); note('c.py', 3); note('a.py', 1);
    assert.deepEqual(words(stepsOf(record)), ['Read b.py', 'Read c.py'], 'an older call that comes late takes no place');
    assert.equal(note('b.py', 4), true);
    assert.deepEqual(words(stepsOf(record)), ['Read c.py', 'Read b.py'], 'a file read again moves, it does not stand twice');
    assert.equal(note('b.py', 4), false, 'the same call from the live frame and from the log');
    assert.equal(note('other.py', 5, { task_id: 'grandchild' }), false);
    assert.deepEqual(words(stepsOf(record)), ['Read c.py', 'Read b.py']);
    // A new attempt starts with none, and a late call of the old one does not come back.
    record.cardAttempt = 1;
    note('one.py', 6, { task_attempt: 1 });
    record.cardAttempt = 2;
    assert.deepEqual(stepsOf(record), [], 'the first attempt did that');
    note('late.py', 7, { task_attempt: 1 });
    note('two.py', 8, { task_attempt: 2 });
    assert.deepEqual(words(stepsOf(record)), ['Read two.py']);
    assert.deepEqual(stepsOf({ ...record, finished: true }), [], 'an ended helper is told by its report');
    const begun = kid({ wordsSince: Date.parse(at(10)) * 1000 });
    assert.equal(noteStep(begun, { ...call('read_file', { path: 'before.py' }), ts: at(9) }), false, 'said before this attempt began');
    clearHelperFaceState(record);
    assert.deepEqual(stepsOf(record), []);
});

test('a session of Claude Code or Codex says the calls it names once their results are in', () => {
    const recent = (rows) => ({ activity: { run_id: 'r', technical: { recent: rows } }, sourceTs: at(1) });
    const row = (seq, label, detail) => ({ seq, actor: 'claude/a01', label, detail });
    const record = kid({ items: [recent([row(1, 'Read', 'Read: /w/queue.py'), row(2, 'Bash', 'Bash: npm test'), row(3, 'tool results', 'Read ok'),
        row(4, 'status', 'thinking')])] });
    assert.deepEqual(words(stepsOf(record)), ['Read queue.py'], 'the command may still run');
    record.items.push({ ...recent([row(4, 'status', 'thinking'), row(5, 'tool results', 'Bash ok')]), sourceTs: at(2) });
    assert.deepEqual(words(stepsOf(record)), ['Read queue.py', 'Ran npm test']);
    record.helperSteps = [{ key: 'x', text: 'Read brief.md', label: 'Read brief.md', at: 9e18 }];
    assert.deepEqual(words(stepsOf(record)), ['Read queue.py', 'Ran npm test'], 'what the watching helper itself did is not the session\'s step');
    const codex = kid({ items: [recent([row(1, 'command', 'ls -la'), row(2, 'tool results', 'command ok'), row(3, 'Grep', 'Grep: src'), row(4, 'tool results', 'Grep ok')])] });
    assert.deepEqual(words(stepsOf(codex)), ['Ran ls -la']);
    assert.deepEqual(stepsOf(kid({ items: [recent([row(1, 'tool results', 'Read ok')])] })), [], 'a record that names no call');
    const cut = `Read: /w/${'long/'.repeat(8)}qu\n⚠️ OMISSION NOTE: truncated at 160 chars; original length 900`;
    assert.deepEqual(stepsOf(kid({ items: [recent([row(1, 'Read', cut), row(2, 'tool results', 'Read ok')])] })), [], 'a path cut short names no file');
});

test('a call of a session that failed is no step, and no later result takes its name', () => {
    const row = (seq, label, detail, extra) => ({ seq, actor: 'claude/a01', label, detail, ...extra });
    const session = (rows, problems = []) => kid({ items: [{ sourceTs: at(1), activity: { run_id: 'r', technical: { recent: rows },
        parts: [{ kind: 'message', actor: 'claude/a01', text: 'Edit', seq: 90 }, ...problems.map((seq) => ({ kind: 'problem', actor: 'claude/a01', label: 'Edit', text: 'not found', seq }))] } }] });
    const edit = (seq, name) => row(seq, 'Edit', `Edit: /w/${name}`), ok = (seq) => row(seq, 'tool results', 'Edit ok');
    assert.deepEqual(words(stepsOf(session([edit(1, 'wrong.py'), edit(3, 'right.py'), ok(4)], [2]))), ['Edited right.py']);
    assert.deepEqual(words(stepsOf(session([edit(1, 'a.py'), edit(2, 'b.py'), ok(3), ok(4)]))), ['Edited a.py', 'Edited b.py'], 'two at once, both done');
    assert.deepEqual(words(stepsOf(session([edit(1, 'a.py'), edit(2, 'b.py'), ok(3), edit(5, 'c.py'), ok(6)], [4]))), ['Edited c.py'], 'one of two at once failed: nobody says which');
    // The other actor's and the other run's call of the same name is another call.
    const two = session([edit(1, 'a.py'), { ...ok(2), actor: 'claude/a02' }]);
    two.items.push({ sourceTs: at(2), activity: { run_id: 'other', technical: { recent: [ok(3)] } } });
    assert.deepEqual(stepsOf(two), []);
});

test('only the attempt at work counts, whenever its start is heard, and an earlier session hides no step of the helper itself', () => {
    const record = kid();
    noteStep(record, { ...call('read_file', { path: 'old.py' }), ts: at(5) });
    const session = { sourceTs: at(6), activity: { run_id: 'r', technical: { recent: [{ seq: 1, actor: 'a', label: 'Read', detail: 'Read: /w/older.py' }, { seq: 2, actor: 'a', label: 'tool results', detail: 'Read ok' }] } } };
    record.wordsSince = Date.parse(at(10)) * 1000;
    assert.deepEqual(stepsOf(record), [], 'its start was heard after the call');
    record.items.push(session);
    noteStep(record, { ...call('read_file', { path: 'today.py' }), ts: at(12) });
    assert.deepEqual(words(stepsOf(record)), ['Read today.py']);
    record.items.push({ ...session, sourceTs: at(13) });
    assert.deepEqual(words(stepsOf(record)), ['Read older.py'], 'a session of this attempt speaks for it');
});

test('the records of a session are walked again only when another one came', () => {
    let walks = 0;
    const activity = (seq, name) => ({ run_id: 'r', get technical() {
        walks += 1;
        return { recent: [{ seq, actor: 'a', label: 'Read', detail: `Read: /w/${name}` }, { seq: seq + 1, actor: 'a', label: 'tool results', detail: 'Read ok' }] };
    } });
    const record = kid({ items: [{ sourceTs: at(1), activity: activity(1, 'a.py') }] });
    for (let i = 0; i < 5; i += 1) assert.deepEqual(words(stepsOf(record)), ['Read a.py']);
    assert.equal(walks, 1);
    record.items.push({ sourceTs: at(2), activity: activity(3, 'b.py') });
    assert.deepEqual([words(stepsOf(record)), walks], [['Read a.py', 'Read b.py'], 3]);
});

const reader = (t, answer) => {
    const asked = [], prior = globalThis.fetch;
    globalThis.fetch = (url) => { asked.push(String(url)); return answer(); };
    t.after(() => { globalThis.fetch = prior; });
    return asked;
};
const entries = (rows) => Promise.resolve({ ok: true, json: async () => ({ entries: rows }) });

test('a helper opened after a reload reads its own calls once, and only while fewer than two are known', async (t) => {
    const row = (path, second, extra = {}) => ({ ...call('read_file', { path }), ts: at(second), invocation_id: path, ...extra });
    const asked = reader(t, () => entries([row('old.py', 1), row('kids.py', 7, { task_id: 'grandchild' }), row('a.py', 5), row('b.py', 6), row('refused.py', 8, { status: 'refused' })]));
    const record = kid({ wordsSince: Date.parse(at(3)) * 1000 });
    let painted = 0;
    record.paintMeta = () => { painted += 1; };
    await readSteps(record);
    assert.deepEqual(asked, ['/api/logs/tools?task_id=kid&limit=20']);
    assert.deepEqual([words(stepsOf(record)), painted], [['Read a.py', 'Read b.py'], 1], 'nothing of another task, of an earlier attempt or refused');
    await readSteps(record);
    await readSteps(kid({ finished: true }));
    await readSteps(kid({ executorChip: { harness: 'claude' } }));
    assert.equal(asked.length, 1, 'two steps known, a helper that ended, a helper that watches a session: no read');
});

test('an answer that comes after another helper was opened, another attempt began or this one was opened again is let go', async (t) => {
    let answer;
    reader(t, () => new Promise((resolve) => { answer = resolve; }));
    const rows = { ok: true, json: async () => ({ entries: [{ ...call('read_file', { path: 'a.py' }), ts: at(1) }] }) };
    for (const [meanwhile, kept] of [[() => {}, 1], [(r) => { r.root.dataset.mapPlace = 'off'; }, 0], [(r) => { r.cardAttempt = 2; }, 0], [(r) => { r.finished = true; }, 0],
        [(r) => { r.stepRead = {}; }, 0]]) {
        const record = kid({ cardAttempt: 1 }), read = readSteps(record);
        meanwhile(record);
        answer(rows);
        await read;
        assert.equal((record.helperSteps || []).length, kept, String(meanwhile));
    }
});

test('in a room the steps follow the helper\'s own live calls', async (t) => {
    const room = helperRoom(t);
    await room.refresh();
    room.chat({ role: 'assistant', is_progress: true, content: 'I start', text: 'I start', task_id: 'kid', ts: at(1), subagent_event: 'progress', task_attempt: 1, ...lineage('kid') });
    room.state({ kid: member('working', { task_attempt: 1 }) });
    for (const [path, second] of [['a.py', 2], ['b.py', 3], ['c.py', 4]]) {
        room.log({ ...call('read_file', { path }), type: 'tool_call_finished', ts: at(second), invocation_id: path, task_attempt: 1 });
    }
    assert.deepEqual(words(stepsOf(room.record('kid'))), ['Read b.py', 'Read c.py']);
});
