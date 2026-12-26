import assert from 'node:assert/strict';
import test from 'node:test';
import { accountGroups, daemonStatusLine, serviceBannerLine } from '../modules/harness_accounts.js';
import { statusUnavailableNote } from '../modules/claudexor_status_store.js';

const HOLDS = 'Claudexor is recovering after its start and takes no new work until it is ready. ';
const RECOVERING = `${HOLDS}This page updates by itself.`;
const CALM = 'It takes no new work until it is ready. No need to restart it; this page updates by itself.';
const BESIDE_A_FAULT = 'It takes no new work until it is ready. This page updates by itself.';

// An answer of a recovering engine: each listed facet refused with its own code, the others answered.
function recovering(codes = {}) {
    const payload = status();
    payload.daemon.servingMode = 'recovery_only';
    const refused = { catalog: 'daemon_recovery_only', accounts: 'daemon_recovery_only', quota: 'daemon_recovery_only', ...codes };
    payload.reads = Object.fromEntries(Object.entries(refused).map(([facet, code]) => [facet, code ? 'failed' : 'ok']));
    payload.facets = Object.fromEntries(Object.entries(refused).map(([facet, error]) => [facet, { error }]));
    return payload;
}

// The store as the banner and the list see it, over one answer.
const holding = (snapshot, reads = snapshot.reads, error = '') => ({ snapshot, reads, loading: false, everSettled: true,
    facet: (name) => reads[name],
    unavailableNote: (facet, { subject = '' } = {}) => statusUnavailableNote(reads[facet], {
        error: error || snapshot.facets?.[facet]?.error || '', facet, subject,
    }),
});

const times = (text, part) => text.split(part).length - 1;

function status() {
    return {
        daemon: { state: 'running', engine_version: '4.0.0', servingMode: 'normal',
            loop: { windowMs: 10004, delay: { p99Ms: 3.4, maxMs: 9 }, utilization: 0.25 },
            store: { integrity: 'ok', flusher: { state: 'up' }, flush_lag_ms: 7,
                wal_bytes: 2 ** 20, obligations_open: 0, migration: null },
            capacity: { maxConcurrent: 'unlimited', maxConcurrentModelOperations: 8,
                maxConcurrentNonModelJobs: 'unlimited', sources: {
                    max_concurrent: 'default', max_concurrent_model_operations: 'config',
                    max_concurrent_non_model_jobs: 'environment',
                } },
            admission: { active: { model: 1, non_model: 24 }, queued: { model: 0, non_model: 3 } },
        },
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
    };
}

// The banner's Diagnostics as `Label: value` lines, the words the long banner used to carry.
const diagnostics = (line) => (line.facts || []).map(([label, value]) => `${label}: ${value}`).join(' · ');

test('the daemon banner says ready and keeps measured loop, store and admission in its Diagnostics', () => {
    const payload = status();
    const original = structuredClone(payload);
    const line = daemonStatusLine(payload);
    assert.equal(line.tone, 'ok');
    assert.equal(line.text, 'Claudexor ready');
    assert.equal(line.version, 'engine 4.0.0');
    assert.match(diagnostics(line), /Loop: p99 3\.4 ms, max 9 ms, busy 25% \(10004 ms window\)/);
    assert.match(diagnostics(line), /Store: integrity ok, flusher up, flush lag 7 ms, WAL 1\.0 MiB, obligations 0/);
    assert.match(diagnostics(line), /Jobs: model 1 active \/ 0 queued; other 24 active \/ 3 queued/);
    assert.match(diagnostics(line), /Effective caps: total unlimited \(default\), model 8 \(config\), other unlimited \(environment\)/);
    assert.doesNotMatch(line.text + diagnostics(line), /Import|recovering|restartRequired/);
    assert.deepEqual(payload, original); // A display never changes caps or admission.
});

test('recovery is running with import progress and unknown SQL measurements, never ready', () => {
    const payload = status();
    payload.daemon.servingMode = 'recovery_only';
    payload.daemon.store = { integrity: null, flusher: null, flush_lag_ms: null,
        wal_bytes: null, obligations_open: null, migration: {
            phase: 'verifying', completedPartitions: 2, totalPartitions: 3,
            processedBytes: 2 ** 20, totalBytes: 2 ** 21, currentPartition: 'project-fixture',
        } };
    payload.daemon.loop = null;
    const line = daemonStatusLine(payload);
    assert.equal(line.tone, 'muted');
    // What blocks work stays on the line in plain words; the import's own names and the store's figures are Diagnostics.
    assert.equal(line.text, `Claudexor is checking the saved data it moved to a new format: 2 of 3 parts, 1.0 of 2.0 MiB. ${CALM}`);
    assert.match(diagnostics(line), /Import: verifying, 2\/3 partitions, 1\.0\/2\.0 MiB \(project-fixture\)/);
    assert.match(diagnostics(line), /Store: integrity unknown, flusher unknown, flush lag unknown, WAL unknown, obligations unknown/);
    assert.doesNotMatch(line.text + diagnostics(line), /Claudexor ready|Loop:|obligations 0|flush lag 0/);
});

test('a stale account facet cannot hide engine recovery or erase its retained accounts', () => {
    const snapshot = status();
    snapshot.daemon.servingMode = 'recovery_only';
    snapshot.daemon.store.migration = { phase: 'importing', completedPartitions: 0,
        totalPartitions: 3, processedBytes: 0, totalBytes: 2 ** 21, currentPartition: null };
    snapshot.reads.accounts = 'failed';
    snapshot.facets = { accounts: { stale: true, observed_at: '2026-10-11T01:02:03Z', error: 'daemon_recovery_only' } };
    snapshot.profiles = { profiles: [{ profile: { profile_id: 'kept-account', harness_id: 'fixture', enabled: true } }] };
    const retained = structuredClone(snapshot);
    const store = { snapshot, reads: snapshot.reads, loading: false, everSettled: true,
        facet: (name) => snapshot.reads[name],
        unavailableNote: (facet, { subject = '' } = {}) => statusUnavailableNote(snapshot.reads[facet], {
            error: 'daemon_recovery_only', facet, subject,
        }),
    };
    const line = serviceBannerLine(store);
    // The refusal is the recovery itself: said once, by the recovery sentence, with no code.
    assert.doesNotMatch(line.text, /could not be read|were not read|daemon_recovery_only/);
    assert.equal(line.text, `Claudexor is moving its saved data to a new format after its start: 0 of 3 parts, 0.0 of 2.0 MiB. ${CALM}`);
    assert.equal(line.tone, 'muted');
    assert.deepEqual(snapshot, retained);
});

test('legacy finite totals keep class caps unknown and missing engine facts stay absent', () => {
    const payload = { daemon: { state: 'running', engine_version: '3.25.1', capacity: { maxConcurrent: 24 } } };
    const text = diagnostics(daemonStatusLine(payload));
    assert.match(text, /total 24 \(source unknown\), model unknown \(source unknown\), other unknown \(source unknown\)/);
    assert.doesNotMatch(text, /unlimited|Loop:|Store:|Jobs:/);
    delete payload.daemon.capacity;
    assert.deepEqual(daemonStatusLine(payload), { tone: 'ok', text: 'Claudexor ready', version: 'engine 3.25.1', facts: [] });
});

test('explicit store failures stay visible without Diagnostics and never reassure ready', () => {
    for (const [integrity, flusher, expected] of [
        ['failed', 'up', ['Store integrity failed']],
        ['ok', 'down', ['Store flusher down']],
        ['failed', 'down', ['Store integrity failed', 'Store flusher down']],
    ]) {
        const payload = status();
        payload.daemon.store.integrity = integrity;
        payload.daemon.store.flusher.state = flusher;
        const original = structuredClone(payload);
        for (const line of [daemonStatusLine(payload), serviceBannerLine({ snapshot: payload,
            reads: payload.reads, everSettled: true })]) {
            assert.equal(line.tone, 'warn');
            assert.doesNotMatch(line.text, /Claudexor ready/);
            for (const fact of expected) assert.equal(line.text.split(fact).length, 2);
            assert.match(diagnostics(line), new RegExp(`integrity ${integrity}, flusher ${flusher}`));
        }
        assert.deepEqual(payload, original);
    }
});

test('store failures retain existing facet and runtime diagnoses without promoting unknowns', () => {
    const payload = status();
    payload.daemon.store.integrity = 'failed';
    payload.daemon.store.flusher.state = 'down';
    payload.reads.quota = 'failed';
    const store = { snapshot: payload, reads: payload.reads, everSettled: true,
        unavailableNote: () => ({ tone: 'warn', text: 'Limits could not be read.' }) };
    const partial = serviceBannerLine(store);
    assert.match(partial.text, /Limits could not be read/);
    assert.equal(partial.text.split('Store integrity failed').length, 2);
    assert.equal(partial.text.split('Store flusher down').length, 2);
    payload.daemon.runtime = { state: 'error', last_error: 'engine installation failed' };
    const repair = daemonStatusLine(payload);
    assert.equal(repair.tone, 'error');
    assert.match(repair.text, /Claudexor needs repair: engine installation failed/);
    assert.match(repair.text, /Store integrity failed/);
    for (const [integrity, flusher] of [[null, null], ['pending', 'starting']]) {
        const pending = status();
        pending.daemon.store.integrity = integrity;
        pending.daemon.store.flusher = flusher ? { state: flusher } : null;
        const line = daemonStatusLine(pending);
        assert.equal(line.tone, 'ok');
        assert.equal(line.text, 'Claudexor ready');
        assert.doesNotMatch(line.text, /failed|down/);
    }
});

test('a store failure and an Extra CA refusal do not erase an unread roster', () => {
    const snapshot = status();
    snapshot.daemon.store.integrity = 'failed';
    snapshot.daemon.extra_ca = { refused: 'file_unreadable' };
    snapshot.reads.accounts = 'not_read';
    const line = serviceBannerLine({ snapshot, reads: snapshot.reads, everSettled: true,
        unavailableNote: (facet, { subject } = {}) => statusUnavailableNote(snapshot.reads[facet], { facet, subject }) });
    assert.match(line.text, /Your agents and subscription limits were read normally/);
    assert.match(line.text, /agent accounts were not read for this view/);
    assert.equal(line.text.split('Store integrity failed').length, 2);
    assert.equal(line.text.split('Extra certificate bundle not used at startup').length, 2);
    assert.equal(line.tone, 'warn');
});

test('invalid partial values do not imply healthy zero or an unlimited default', () => {
    const payload = status();
    payload.daemon.loop = { windowMs: null, delay: null, utilization: 2 };
    payload.daemon.store = { integrity: 'failed', flusher: { state: 'down' },
        flush_lag_ms: null, wal_bytes: null, obligations_open: null };
    payload.daemon.admission = { active: { model: 0, non_model: null }, queued: null };
    for (const invalid of [null, 0, -1, true, 1.5, '24', Number.MAX_SAFE_INTEGER + 1]) {
        payload.daemon.capacity = { maxConcurrent: invalid };
        const text = diagnostics(daemonStatusLine(payload));
        assert.match(text, /Loop: p99 unknown, max unknown, busy unknown/);
        assert.match(text, /integrity failed, flusher down/);
        assert.match(text, /model 0 active \/ unknown queued; other unknown active \/ unknown queued/);
        assert.match(text, /Effective caps: total unknown/);
        assert.doesNotMatch(text, /unlimited|WAL 0|obligations 0|p99 0/);
    }
});

test('one ordinary recovery is one quiet line, whichever reads it refused and whether or not its mode was read', () => {
    for (const [name, payload] of [
        ['all three', recovering()],
        ['only accounts', recovering({ catalog: '', quota: '' })],
        ['all but the catalog', recovering({ catalog: '' })],
        ['mode unread', (() => { const p = recovering(); delete p.daemon.servingMode; return p; })()],
        ['no word of the store', (() => { const p = recovering(); delete p.daemon.store; return p; })()],
        ['a crash before the owner\'s Restart', (() => { const p = recovering();
            p.daemon.last_exit = { phase: 'serving', classification: 'heap_exhausted', exit_signal: 6, before_restart: true }; return p; })()],
    ]) {
        for (const line of [daemonStatusLine(payload), serviceBannerLine(holding(payload))]) {
            assert.equal(line.tone, 'muted', name);
            assert.equal(line.text, RECOVERING, name);
        }
    }
    // Another process of this installation saw the clean end of the engine the owner restarted: no fault.
    const restarted = recovering();
    restarted.daemon.last_exit = { phase: 'serving', classification: 'unclassified', exit_code: 0, exit_signal: null };
    const line = serviceBannerLine(holding(restarted));
    assert.deepEqual([line.tone, line.text], ['muted', RECOVERING]);
    assert.match(diagnostics(line), /Last stop: unclassified while serving \(exit code 0\)/);
    // No engine runs at all: the same clean end is the reason the line gives.
    const stopped = status();
    Object.assign(stopped.daemon, { state: 'stale', self_started: false, last_exit: restarted.daemon.last_exit });
    delete stopped.daemon.servingMode;
    stopped.reads = { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' };
    for (const shown of [daemonStatusLine(stopped), serviceBannerLine(holding(stopped))]) {
        assert.match(shown.text, /Last stop: unclassified while serving \(exit code 0\)/);
        assert.doesNotMatch(diagnostics(shown), /Last stop/);
    }
});

test('an import that moves is calm and says how far it is; a failed one is a fault that says what a person can do', () => {
    const MOVING = 'Claudexor is moving its saved data to a new format after its start: 1 of 3 parts, 2.0 of 4.0 MiB. ';
    const CHECKING = 'Claudexor is checking the saved data it moved to a new format: 1 of 3 parts, 2.0 of 4.0 MiB. ';
    const importing = (phase, figures = { processedBytes: 2 ** 21, totalBytes: 2 ** 22 }) => {
        const payload = recovering();
        payload.daemon.store.migration = { phase, completedPartitions: 1, totalPartitions: 3, ...figures };
        return payload;
    };
    for (const [phase, sentence] of [['reading', MOVING], ['importing', MOVING], ['verifying', CHECKING], ['complete', MOVING], ['publishing', MOVING]]) {
        for (const line of [daemonStatusLine(importing(phase)), serviceBannerLine(holding(importing(phase)))]) {
            assert.deepEqual([line.tone, line.text], ['muted', `${sentence}${CALM}`], phase);
        }
    }
    assert.equal(daemonStatusLine(importing('importing', {})).text, `Claudexor is moving its saved data to a new format after its start. ${CALM}`,
        'figures nobody measured are not shown');
    assert.equal(daemonStatusLine(importing(null)).text, RECOVERING);
    const failed = serviceBannerLine(holding(importing('failed')));
    assert.equal(failed.tone, 'warn');
    assert.match(failed.text, /^Claudexor could not move its saved data to a new format and takes no new work\. Restart Claudexor, .* tries again/);
    assert.doesNotMatch(failed.text, /until it is ready|updates by itself|No need/, 'nothing promises that the engine manages alone');
    assert.doesNotMatch(failed.text, /\b(keep|kept|parts|already moved)/, 'a damaged copy is built anew, so nothing says what a restart keeps');
    assert.match(diagnostics(failed), /Import: failed, 1\/3 partitions/);
    // Anything else that is wrong takes the reassurance back, wherever on the line it stands.
    for (const [name, spoil, options] of [
        ['a crash', (p) => { p.daemon.last_exit = { phase: 'serving', classification: 'heap_exhausted', exit_signal: 6 }; }],
        ['certificates', (p) => { p.daemon.extra_ca = { refused: 'file_unreadable' }; }],
        ['the store', (p) => { p.daemon.store.flusher.state = 'down'; }],
        ['another failed read', (p) => { p.facets.accounts.error = 'daemon_unreachable'; }],
        ['the runtime', (p) => { p.daemon.runtime = { state: 'error', last_error: 'install failed' }; }],
        ['a program gone', () => {}, { programProblem: { code: 'x', message: 'y', context: { observedAt: '2026-10-11T01:02:03Z' } } }],
    ]) {
        const payload = importing('importing');
        spoil(payload);
        const line = serviceBannerLine(holding(payload), options);
        assert.notEqual(line.tone, 'muted', name);
        assert.ok(line.text.endsWith(`${MOVING}${BESIDE_A_FAULT}`), `${name}: ${line.text}`);
        assert.doesNotMatch(line.text, /[Nn]o need to restart/, name);
    }
});

test('a real fault that arrives during a recovery keeps its words and its tone beside the one sentence', () => {
    for (const [name, spoil, tone, expected] of [
        ['store integrity', (p) => { p.daemon.store.integrity = 'failed'; }, 'warn', /Store integrity failed/],
        ['flusher', (p) => { p.daemon.store.flusher.state = 'down'; }, 'warn', /Store flusher down/],
        ['certificates', (p) => { p.daemon.extra_ca = { refused: 'file_unreadable' }; }, 'warn', /Extra certificate bundle not used at startup/],
        ['another refusal', (p) => { p.facets.accounts.error = 'daemon_unreachable'; }, 'warn',
            /Your agent accounts could not be read \(daemon_unreachable\)/],
        ['unasked stop', (p) => { p.daemon.last_exit = { phase: 'serving', classification: 'heap_exhausted', exit_signal: 6 }; }, 'warn',
            /Last stop: heap exhausted while serving \(signal 6\)/],
        ['failed start', (p) => { p.daemon.last_exit = { phase: 'startup', classification: 'unclassified', exit_code: 0 }; }, 'warn',
            /Last stop: unclassified during startup \(exit code 0\)/],
        ['repair', (p) => { p.daemon.runtime = { state: 'error', last_error: 'install failed' }; }, 'error', /needs repair: install failed/],
    ]) {
        const payload = recovering();
        spoil(payload);
        const line = serviceBannerLine(holding(payload));
        assert.equal(line.tone, tone, name);
        assert.match(line.text, expected, name);
        assert.equal(times(line.text, HOLDS), 1, name);
        assert.ok(line.text.includes(RECOVERING), name);
        assert.doesNotMatch(line.text, /[Nn]o need to restart|restart Claudexor/, name);
        assert.doesNotMatch(line.text, /subscription limits could not be read|daemon_recovery_only/, name);
    }
    const foreign = recovering();
    foreign.daemon.ownership_problem = 'marker names another home';
    const owned = serviceBannerLine(holding(foreign));
    assert.equal(owned.tone, 'error');
    assert.match(owned.text, /not managed from here: marker names another home/);
    const held = recovering();
    const lost = serviceBannerLine(holding(held, { catalog: 'transport', accounts: 'transport', quota: 'transport' }, 'Failed to fetch'));
    assert.equal(lost.tone, 'error');
    assert.match(lost.text, /Could not read your agents, accounts and limits \(Failed to fetch\)/);
    assert.doesNotMatch(lost.text, /recovering/, 'a held phase is no news of an engine nobody reached');
});

test('a newer engine or a staged update keeps its own warning through a recovery, with no refused read beside it', () => {
    for (const [runtime, expected] of [
        [{ state: 'newer_serving', target_version: '3.9.0' }, /pins older Claudexor 3\.9\.0/],
        [{ state: 'update_staged', staged_version: '4.1.0' }, /Claudexor 4\.1\.0 is ready and will activate/],
    ]) {
        const payload = recovering();
        payload.daemon.runtime = runtime;
        for (const line of [daemonStatusLine(payload), serviceBannerLine(holding(payload))]) {
            assert.equal(line.tone, 'warn', runtime.state);
            assert.match(line.text, expected);
            assert.equal(times(line.text, HOLDS), 1, runtime.state);
            assert.ok(line.text.includes(RECOVERING), runtime.state);
            assert.doesNotMatch(line.text, /were not read|did not complete|daemon_recovery_only/, runtime.state);
        }
    }
});

test('a program without a listed account is only not checked yet while the engine recovers', () => {
    const label = (payload) => accountGroups(payload, { accountsRead: payload.reads.accounts })
        .find((group) => group.harness === 'claude').status.label;
    assert.equal(label(recovering()), 'Not checked yet');
    assert.equal(label(recovering({ accounts: 'daemon_unreachable' })), 'Not checked: the daemon did not answer this read');
});
