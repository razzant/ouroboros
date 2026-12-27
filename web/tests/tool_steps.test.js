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
