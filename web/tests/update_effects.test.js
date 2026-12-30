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

test('a backward pin says the server sentence Restore says, and replacement uses its own pin', () => {
    // One sentence, one place (ouroboros/engine_pin_policy.py): Apply and Replace carry the rule's own lines.
    const said = ['Claudexor 4.5.0 is serving now. The selected version pins the older 4.4.0, so 4.5.0 keeps serving.',
        'Once it stops, 4.4.0 cannot start with the data 4.5.0 used.'];
    const data = preflight({ action: 'keep', direction: 'backward', target: { version: '4.4.0' }, lines: said });
    const text = updateEffectsText(data);
    assert.ok(text.includes(`Claudexor: 4.5.0 → 4.4.0.\n\n${said.join(' ')}`), text);
    assert.doesNotMatch(text, /keeps the serving engine running|cold start needs a body|restoring code does not downgrade/);
    assert.doesNotMatch(text, /end all its active runs/);
    assert.match(updateEffectsText(data, { replace: true }), /end all its active runs/);
    // An older core's backward preflight carries no sentence: its versions still name the cold-start remedy.
    const older = updateEffectsText(preflight({ action: 'keep', direction: 'backward', target: { version: '4.4.0' } }));
    assert.match(older, /cold start needs a body pinning 4\.5\.0 or newer/);
    // An unchanged pin without the server's sentence keeps its own short words.
    const kept = updateEffectsText(preflight({ action: 'keep', direction: 'unchanged' }));
    assert.match(kept, /This pin keeps the serving engine running\.[\s\S]*restoring code does not downgrade it/);
});

test('the server sentence is said whenever it is sent, also for an engine that is stopped or recovering', () => {
    // With no live backward direction (the engine stopped, or answering in recovery only) the
    // server stands in with the record of what served this data; its lines are said, never gated on the live pin rule.
    const recorded = ["Claudexor 6.6.4 served this computer's engine data (recorded 2026-12-08T10:00:00+00:00). The selected "
        + 'version pins the older 6.6.3.', 'Once it stops, 6.6.3 cannot start with the data 6.6.4 used.'];
    const stopped = updateEffectsText(preflight({ action: 'unknown', direction: 'unknown', serving: null,
        target: { version: '6.6.3' }, lines: recorded }));
    assert.ok(stopped.includes(`Claudexor: unknown → 6.6.3.\n\nThe engine transition could not be confirmed; active runs `
        + `may end.\n\n${recorded.join(' ')}`), stopped);
    assert.doesNotMatch(stopped, /cold start needs a body|restoring code does not downgrade/);
    const recovering = updateEffectsText(preflight({ action: 'keep', direction: 'unchanged', lines: recorded }));
    assert.ok(recovering.includes(recorded.join(' ')) && !/keeps the serving engine running/.test(recovering), recovering);
    const replaced = updateEffectsText(preflight({ action: 'replace', direction: 'forward', lines: recorded }));
    assert.ok(replaced.includes(`end all its active runs, including other work.\n\n${recorded.join(' ')}`), replaced);
    const silent = updateEffectsText(preflight({ action: 'unknown', direction: 'unknown', serving: null, lines: [] }));
    assert.match(silent, /could not be confirmed[\s\S]*restoring code does not downgrade it/);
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
    const api = (answer) => ({ updateRemoteImpact: async (target, options) => { asked.push([target, options]); if (answer instanceof Error) throw answer; return answer; } });
    assert.equal(REMOTE_IMPACT_HEADING, 'Connected computers after this change');
    assert.equal(await remoteImpactText(api({ supported: false, lines: ['build-box: running sessions stop at the restart', ''] }), 'abc123'),
        '\n\nConnected computers after this change\nbuild-box: running sessions stop at the restart');
    assert.deepEqual(asked, [['abc123', { engine: false }]], 'the exact target, and no engine handshake for Update or Replace');
    assert.equal(await remoteImpactText(api({ supported: true, lines: ['ignored'] })), '', 'a target that keeps them adds nothing');
    assert.equal(await remoteImpactText(api({ supported: false, lines: [] })), '', 'nothing to say adds nothing');
    assert.equal(await remoteImpactText(api(new Error('HTTP 500'))), '\n\nEffect on connected computers could not be read.');
    const source = (await import('node:fs')).readFileSync(new URL('../modules/updates.js', import.meta.url), 'utf8');
    assert.equal(source.match(/await remoteImpactText\(/g).length, 3, 'Restore, Update and Replace each ask before confirming');
});

test('Restore says the server engine sentence before its press, never Apply lines, and a failed read never blocks', async () => {
    const { ENGINE_IMPACT_HEADING, ENGINE_IMPACT_UNREAD, engineImpactText, remoteImpactText } = await import('../modules/update_effects.js');
    const said = ['Claudexor 6.6.4 is serving now. The selected version pins the older 6.6.3, so 6.6.4 keeps serving.',
        'Once it stops, 6.6.3 cannot start with the data 6.6.4 used.', ''];
    const asked = [];
    const api = (answer) => ({ updateRemoteImpact: async (_target, options) => { asked.push(options); if (answer instanceof Error) throw answer; return answer; } });
    const engine = (answer) => remoteImpactText(api(answer), 'v1', { engine: true });
    // The engine paragraph comes first under its own heading (the owner's "loudly"), alone when connected computers
    // keep their sessions, then the computers'.
    assert.equal(ENGINE_IMPACT_HEADING, 'Claudexor on this computer after this change');
    assert.equal(await engine({ supported: true, lines: [], engine: { lines: said } }), `\n\n${ENGINE_IMPACT_HEADING}\n${said[0]}\n${said[1]}`);
    assert.deepEqual(asked, [{ engine: true }], 'Restore alone asks the server for its engine');
    assert.equal(await engine({ supported: false, lines: ['build-box: stops'], engine: { lines: said } }),
        `\n\n${ENGINE_IMPACT_HEADING}\n${said[0]}\n${said[1]}\n\nConnected computers after this change\nbuild-box: stops`);
    // An inspection that failed is an HTTP 200 whose lines say so (ouroboros/update_impact.py): shown, never hidden.
    const unchecked = 'The engine effect of this change could not be checked: the selected version\'s Claudexor pin could not be read.';
    assert.equal(await engine({ supported: true, lines: [], engine: { error: 'runtime_pin_invalid', lines: [unchecked] } }),
        `\n\n${ENGINE_IMPACT_HEADING}\n${unchecked}`);
    // What that version cannot read of the saved calls is a paragraph of its own, between the engine and the computers.
    const records = 'That version cannot read the saved model and tool calls of 41 finished tasks until you update again: they are compressed. Nothing is lost.';
    assert.equal(await engine({ supported: false, lines: ['build-box: stops'], engine: { lines: [unchecked] }, records: { lines: [records] } }),
        `\n\n${ENGINE_IMPACT_HEADING}\n${unchecked}\n\n${records}\n\nConnected computers after this change\nbuild-box: stops`);
    assert.equal(await remoteImpactText(api({ supported: true, lines: [], records: { lines: [records] } }), 'v1'), '');
    assert.equal(await remoteImpactText(api({ supported: true, lines: [], records: { lines: [records] } }), 'v1', { records: true }),
        `\n\n${records}`, 'Replace lands on that version exactly, as Restore does');
    // Silent for an unchanged or forward pin (no lines); Update and Replace never take this paragraph.
    assert.equal(await engine({ supported: true, lines: [], engine: { lines: [] } }), '');
    assert.equal(await remoteImpactText(api({ supported: true, lines: [], engine: { lines: said } }), 'v1'), '');
    assert.equal(engineImpactText(undefined), '');
    for (const apply of ['Running tasks stop', 'Python', 'SQLite', 'Currently active engine work']) {
        assert.ok(!(await engine({ supported: true, lines: [], engine: { lines: said } })).includes(apply), apply);
    }
    // A core older than this page answers without the engine field: the paragraph says it was not checked, never
    // silence, while a current core's checked-empty answer stays quiet (above).
    const { ENGINE_IMPACT_UNCHECKED } = await import('../modules/update_effects.js');
    assert.equal(await engine({ supported: true, lines: [] }), `\n\n${ENGINE_IMPACT_HEADING}\n${ENGINE_IMPACT_UNCHECKED}`);
    assert.equal(await engine({ supported: false, lines: ['build-box: stops'] }),
        `\n\n${ENGINE_IMPACT_HEADING}\n${ENGINE_IMPACT_UNCHECKED}\n\nConnected computers after this change\nbuild-box: stops`);
    // A failed read says both are unknown and returns at once: Restore anyway stays possible.
    assert.equal(await engine(new Error('HTTP 500')), `\n\n${ENGINE_IMPACT_UNREAD}.`);
});
