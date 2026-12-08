import assert from 'node:assert/strict';
import test from 'node:test';
import { updateEffectsText } from '../modules/update_effects.js';

const preflight = (engine, active = { status: 'known', model: 2, non_model: 3 }) => ({
    merge_plan: { target_sha: 'target' },
    effects: { target_sha: 'target', active_work: active,
        engine: { serving: { version: '4.5.0' }, target: { version: '4.6.2' }, ...engine },
        replacement_engine: { serving: { version: '4.5.0' }, target: { version: '4.6.2' }, action: 'replace' },
        runtime: { installed: { python: '3.10.19', sqlite: '3.50.4' }, bundle: { python: '3.10.22', sqlite: '3.53.1' } },
    },
});

test('Apply shows shared-engine interruption, current work, and the unchanged interpreter', () => {
    const text = updateEffectsText(preflight({ action: 'replace', direction: 'forward' }));
    for (const phrase of ['4.5.0 → 4.6.2', 'end all its active runs', 'including other work',
        '2 model call(s), 3 other job(s)', 'forward-only', 'Python 3.10.19, SQLite 3.50.4',
        'Python 3.10.22, SQLite 3.53.1', 'keeps the interpreter and SQLite']) assert.ok(text.includes(phrase), phrase);
});

test('a backward pin explains its cold-start limit and replacement uses its own pin', () => {
    const data = preflight({ action: 'keep', direction: 'backward', target: { version: '4.4.0' } });
    assert.match(updateEffectsText(data), /keeps the serving engine running/);
    assert.match(updateEffectsText(data), /cold start needs a body pinning 4.5.0 or newer/);
    assert.doesNotMatch(updateEffectsText(data), /end all its active runs/);
    assert.match(updateEffectsText(data, { replace: true }), /end all its active runs/);
});

test('unreadable or differently bound observations never become zero work', () => {
    for (const data of [undefined, {}, preflight({ action: 'unknown' }, { status: 'unknown', total: null }),
        { ...preflight({ action: 'replace' }), merge_plan: { target_sha: 'moved' } }]) {
        const text = updateEffectsText(data);
        assert.match(text, /Currently active engine work: unknown/);
        assert.doesNotMatch(text, /0 model call|0 other job/);
    }
    assert.match(updateEffectsText(preflight({ action: 'keep' }, { status: 'known', model: 0, non_model: 0 })), /0 model call/);
});

test('every Update and Replace leads with what the restart does to tasks, whatever the engine facts are', () => {
    const facts = [/^Running tasks stop and continue by themselves after the restart, from their last saved step/,
        /waiting and sleeping tasks and the runnable queue return too, and schedules are kept/,
        /no need to pause anything first\.\n\nTasks already paused or held stay so until they are resumed\./,
        /Not continued: a place conversation cut mid-turn, a task with nothing saved to continue from, and services/,
        /A task the restart holds instead of continuing waits for Resume\.\n\nClaudexor: /];
    // A fixed effect, not an observation: an unreadable or re-bound preflight says it too.
    for (const data of [undefined, {}, preflight({ action: 'keep' }), preflight({ action: 'replace' }),
        preflight({ action: 'unknown' }, { status: 'unknown', total: null })]) {
        for (const options of [undefined, { replace: true }]) {
            const text = updateEffectsText(data, options);
            for (const fact of facts) assert.match(text, fact);
        }
    }
    // The engine's admission count is not this installation's task count, and says so beside that paragraph.
    const known = updateEffectsText(preflight({ action: 'keep' }));
    assert.match(known, /Currently active engine work: 2 model call\(s\), 3 other job\(s\)\./);
    assert.doesNotMatch(known, /Currently active: /);
});

test('a version change says what it does to connected computers before its press, and a failed read never blocks', async () => {
    const { REMOTE_IMPACT_HEADING, remoteImpactText } = await import('../modules/update_effects.js');
    const asked = [];
    const api = (answer) => ({ updateRemoteImpact: async (target) => { asked.push(target); if (answer instanceof Error) throw answer; return answer; } });
    assert.equal(REMOTE_IMPACT_HEADING, 'Connected computers after this change');
    assert.equal(await remoteImpactText(api({ supported: false, lines: ['build-box: running sessions stop at the restart', ''] }), 'abc123'),
        '\n\nConnected computers after this change\nbuild-box: running sessions stop at the restart');
    assert.deepEqual(asked, ['abc123'], 'the exact target is asked about');
    assert.equal(await remoteImpactText(api({ supported: true, lines: ['ignored'] })), '', 'a target that keeps them adds nothing');
    assert.equal(await remoteImpactText(api({ supported: false, lines: [] })), '', 'nothing to say adds nothing');
    assert.equal(await remoteImpactText(api(new Error('HTTP 500'))), '\n\nEffect on connected computers could not be read.');
    const source = (await import('node:fs')).readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.equal(source.match(/remoteImpactText\(apiClient/g).length, 3, 'Restore, Update and Replace each ask before confirming');
});

test('Restore says the server engine sentence before its press, never Apply lines, and a failed read never blocks', async () => {
    const { ENGINE_IMPACT_UNREAD, engineImpactText, remoteImpactText } = await import('../modules/update_effects.js');
    const said = ['Claudexor 6.6.4 is serving now. The selected version pins the older 6.6.3, so 6.6.4 keeps serving.',
        'Once it stops, 6.6.3 cannot start with the data 6.6.4 used.', ''];
    const api = (answer) => ({ updateRemoteImpact: async () => { if (answer instanceof Error) throw answer; return answer; } });
    const engine = (answer) => remoteImpactText(api(answer), 'v1', { engine: true });
    // The engine paragraph comes first, alone when connected computers keep their sessions, then the computers'.
    assert.equal(await engine({ supported: true, lines: [], engine: { lines: said } }), `\n\n${said[0]} ${said[1]}`);
    assert.equal(await engine({ supported: false, lines: ['build-box: stops'], engine: { lines: said } }),
        `\n\n${said[0]} ${said[1]}\n\nConnected computers after this change\nbuild-box: stops`);
    // Silent for an unchanged or forward pin (no lines); Update and Replace never take this paragraph.
    assert.equal(await engine({ supported: true, lines: [], engine: { lines: [] } }), '');
    assert.equal(await remoteImpactText(api({ supported: true, lines: [], engine: { lines: said } }), 'v1'), '');
    assert.equal(engineImpactText(undefined), '');
    for (const apply of ['Running tasks stop', 'Python', 'SQLite', 'Currently active engine work']) {
        assert.ok(!(await engine({ supported: true, lines: [], engine: { lines: said } })).includes(apply), apply);
    }
    // A failed read says both are unknown and returns at once: Restore anyway stays possible.
    assert.equal(await engine(new Error('HTTP 500')), `\n\n${ENGINE_IMPACT_UNREAD}.`);
    const source = (await import('node:fs')).readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.match(source, /remoteImpactText\(apiClient, target, \{ engine: true \}\)/, 'Restore asks for its engine paragraph');
    assert.doesNotMatch(source, /Engine data cannot be downgraded/, 'the fixed sentence gave way to the concrete one');
});
