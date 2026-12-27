import assert from 'node:assert/strict';
import test from 'node:test';

import {
    WS, decide, decideServedPage, pageOwnedByCore, RECOVERY_HEALTHY_PROBE_LIMIT, SERVER_ANSWERS_EVENT,
    SIGNED_OUT_CODE, WATCHDOG_CLOSE_CODE, watchdogCloseReason,
} from '../modules/ws.js';
import { roomSocket } from '../modules/room_retire.js';

// Behavior coverage for the served-SHA reconciliation contract (netres Lane B):
// one SSOT decision drives both the post-open refresh and the socket-down
// recovery probe. These tests run the real WS code under a mocked browser
// environment (same pattern as client_surface.test.js).

class FakeSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    static CLOSING = 2;
    static CLOSED = 3;
    static instances = [];

    constructor(url) {
        this.url = url;
        this.readyState = FakeSocket.CONNECTING;
        this.sent = [];
        FakeSocket.instances.push(this);
    }

    send(data) { this.sent.push(data); }

    close() {}
}

function installEnv(responses = []) {
    const replaced = [];
    let calls = 0;
    globalThis.WebSocket = FakeSocket;
    FakeSocket.instances = [];
    globalThis.window = {
        location: {
            href: 'http://127.0.0.1:8000/',
            replace: (url) => replaced.push(String(url)),
        },
    };
    globalThis.document = { getElementById: () => null };
    globalThis.fetch = async () => {
        calls += 1;
        // The last scripted response repeats for every later probe.
        const script = responses.length > 1 ? responses.shift() : responses[0];
        if (!script || script.reject) throw new Error('network down');
        return {
            ok: script.ok !== false,
            status: script.status ?? (script.ok === false ? 500 : 200),
            json: async () => {
                if (script.badJson) throw new Error('malformed body');
                return script.body ?? {};
            },
        };
    };
    return {
        replaced,
        fetchCalls: () => calls,
        setFetch: (fn) => { globalThis.fetch = async (...args) => { calls += 1; return fn(...args); }; },
    };
}

function settle(turns = 4) {
    let p = Promise.resolve();
    for (let i = 0; i < turns; i += 1) {
        p = p.then(() => new Promise((resolve) => setTimeout(resolve, 0)));
    }
    return p;
}

async function waitFor(cond, what, maxTurns = 400) {
    for (let i = 0; i < maxTurns; i += 1) {
        if (cond()) return;
        await settle(1);
    }
    throw new Error(`condition not reached: ${what}`);
}

// Stops any chained delay-0 recovery timers so node:test can exit: an OPEN
// socket makes an in-flight probe bail without re-arming, then clear timers.
async function teardown(ws) {
    ws.ws = { readyState: FakeSocket.OPEN };
    await settle(6);
    ws._clearUiRecoveryTimer();
    ws._clearReconnectTimer();
    ws._clearWatchdogTimer();
    ws._clearPostOpenRetryTimer();
    ws.ws = null;
}

// ---------------------------------------------------------------------------
// decide(): the pure SSOT contract.
// ---------------------------------------------------------------------------

test('decide keeps the page on the first-ever connection regardless of SHA state', () => {
    assert.equal(decide(null, 'abc', false), 'keep');
    assert.equal(decide(null, undefined, false), 'keep');
    assert.equal(decide('abc', 'def', false), 'keep');
});

test('decide keeps the page when the served SHA is unchanged', () => {
    assert.equal(decide('abc', 'abc', true), 'keep');
    assert.equal(decide(' abc ', 'abc', true), 'keep');
});

test('decide reloads as changed when the served SHA differs', () => {
    assert.equal(decide('abc', 'def', true), 'reload_changed');
});

test('decide reloads as unknown when a previously-known SHA disappears or garbles', () => {
    assert.equal(decide('abc', undefined, true), 'reload_unknown');
    assert.equal(decide('abc', null, true), 'reload_unknown');
    assert.equal(decide('abc', '', true), 'reload_unknown');
    assert.equal(decide('abc', '   ', true), 'reload_unknown');
    assert.equal(decide('abc', 12345, true), 'reload_unknown');
    assert.equal(decide('abc', { sha: 'abc' }, true), 'reload_unknown');
    // An unproveable PREVIOUS SHA equally forbids the keep claim once the
    // server does serve one.
    assert.equal(decide(null, 'abc', true), 'reload_unknown');
    assert.equal(decide('', 'abc', true), 'reload_unknown');
});

test('decide keeps ONLY on an exact empty-string served SHA with nothing remembered (Q19)', () => {
    // Owner-selected default under uncertainty (netres Q19), narrowed: the
    // server explicitly serves sha="" (unversioned /api/state while
    // current_sha is unset) and no non-empty SHA was ever remembered.
    assert.equal(decide(null, '', true), 'keep');
    assert.equal(decide('', '', true), 'keep');
    assert.equal(decide(undefined, '', true), 'keep');
});

test('decide reloads as unknown for absent/malformed served values even with nothing remembered', () => {
    // Only the exact empty string is the unversioned-install fact; a missing
    // field, parse failure, non-string or whitespace-only value after a
    // previous connection cannot prove the page current.
    assert.equal(decide(null, undefined, true), 'reload_unknown');
    assert.equal(decide(null, null, true), 'reload_unknown');
    assert.equal(decide('', '   ', true), 'reload_unknown');
    assert.equal(decide(undefined, null, true), 'reload_unknown');
    assert.equal(decide(null, 12345, true), 'reload_unknown');
});

// ---------------------------------------------------------------------------
// _refreshStateAfterOpen: post-open reconciliation through the same SSOT.
// ---------------------------------------------------------------------------

test('first open remembers the served SHA without reloading; later opens compare against it', async () => {
    const env = installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._refreshStateAfterOpen(false);
        await settle();
        assert.equal(env.replaced.length, 0);

        // Same SHA after a reconnect: keep.
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 0);

        // Changed SHA after a reconnect: reload (proves the first open stored 'abc').
        env.setFetch(async () => ({ ok: true, json: async () => ({ sha: 'def' }) }));
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
    } finally {
        await teardown(ws);
    }
});

test('an OK state response without a SHA after a reconnect reloads (the closed keep-hole)', async () => {
    const env = installEnv([{ body: {} }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-unknown/);
    } finally {
        await teardown(ws);
    }
});

test('a malformed state body after a reconnect reloads as unknown', async () => {
    const env = installEnv([{ badJson: true }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-unknown/);
    } finally {
        await teardown(ws);
    }
});

test('a non-OK state response after open never reloads', async () => {
    const env = installEnv([{ ok: false, body: {} }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 0);
    } finally {
        await teardown(ws);
    }
});

// A non-answer is no "keep": the comparison a reconnect owes is repeated until the
// server answers or the socket is gone. Delay 0 chains the retries for the test.
test('a non-answer after open is retried until the server answers; a changed SHA then reloads once', async () => {
    const env = installEnv([{ ok: false, body: {} }, { reject: true }, { body: { sha: 'def' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true, 0);
        await waitFor(() => env.replaced.length === 1, 'reload after the third read');
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
        assert.equal(env.fetchCalls(), 3, 'a 500, then a failed request, then the answer');
        await settle(6);
        assert.equal(env.fetchCalls(), 3, 'the answer ends the retries');
        assert.equal(env.replaced.length, 1);
    } finally {
        await teardown(ws);
    }
});

test('a retried post-open read that finds the same SHA keeps the page and stops', async () => {
    const env = installEnv([{ ok: false, body: {} }, { body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true, 0);
        await waitFor(() => env.fetchCalls() === 2, 'second read');
        await settle(6);
        assert.equal(env.fetchCalls(), 2);
        assert.equal(env.replaced.length, 0);
        assert.equal(ws._postOpenRetryTimer, null);
    } finally {
        await teardown(ws);
    }
});

test('a first-open non-answer is retried and stores the baseline without reloading', async () => {
    const env = installEnv([{ ok: false, body: {} }, { body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._refreshStateAfterOpen(false, 0);
        await waitFor(() => ws._lastSha === 'abc', 'baseline stored by the retry');
        assert.equal(env.replaced.length, 0);
    } finally {
        await teardown(ws);
    }
});

test('post-open retries belong to their socket: a cycled connection ends them', async () => {
    const env = installEnv([{ ok: false, body: {} }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws.ws = { readyState: FakeSocket.OPEN };
        ws._refreshStateAfterOpen(true, 0);
        await waitFor(() => env.fetchCalls() >= 3, 'retries chain while the socket lives');
        ws.ws = { readyState: FakeSocket.OPEN };
        await settle(6);
        const calls = env.fetchCalls();
        await settle(6);
        assert.equal(env.fetchCalls(), calls, 'the old socket no longer reads');
        assert.equal(env.replaced.length, 0);
    } finally {
        await teardown(ws);
    }
});

test('a disconnect clears the pending post-open retry', async () => {
    const env = installEnv([{ ok: false, body: {} }]);
    const ws = new WS('ws://unused');
    try {
        ws.connect();
        const socket = FakeSocket.instances[0];
        socket.readyState = FakeSocket.OPEN;
        socket.onopen();
        await waitFor(() => ws._postOpenRetryTimer !== null, 'retry armed after the 500');
        socket.onclose();
        assert.equal(ws._postOpenRetryTimer, null);
        assert.equal(env.replaced.length, 0);
    } finally {
        await teardown(ws);
    }
});

// What rooms read through room_retire.js: the `previouslyConnected` the next open carries, false until a socket of
// this page opened (a failed attempt is none), then true across its drops.
test('previouslyConnected() is false until a socket opened, then holds through a drop', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    const opens = [];
    ws.on('open', (msg) => opens.push(msg.previouslyConnected));
    try {
        assert.equal(ws.previouslyConnected(), false);
        ws.connect();
        FakeSocket.instances[0].onclose();  // the first attempt fails
        assert.equal(ws.previouslyConnected(), false, 'a failed attempt is no connection');
        ws.connect();
        const socket = FakeSocket.instances[1];
        socket.readyState = FakeSocket.OPEN;
        socket.onopen();
        socket.readyState = FakeSocket.CLOSED;
        socket.onclose();
        assert.equal(ws.previouslyConnected(), true, 'down after an open: the next open is a reconnect');
        assert.deepEqual(opens, [false]);
    } finally {
        await teardown(ws);
    }
});

const openSocket = (socket) => { socket.readyState = FakeSocket.OPEN; socket.onopen(); };
const dropSocket = (socket) => { socket.readyState = FakeSocket.CLOSED; socket.onclose(); };

// `failedSetup` rides only the page's first open after an attempt that never opened (#5848). Every other open keeps
// its shape: no such key, not even a false one.
test('a slow first handshake and the reconnects after it open without failedSetup', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    const opens = [];
    ws.on('open', (event) => opens.push(event));
    try {
        ws.connect();
        ws.send({ type: 'chat', content: 'typed while connecting' });  // asks to connect again: no second attempt
        assert.equal(FakeSocket.instances.length, 1);
        openSocket(FakeSocket.instances[0]);
        await settle();  // the post-open read remembers the SHA
        dropSocket(FakeSocket.instances[0]);
        ws.connect();
        dropSocket(FakeSocket.instances[1]);  // a failed reconnect is no failed setup
        ws.connect();
        openSocket(FakeSocket.instances[2]);
        assert.deepStrictEqual(opens, [{ previouslyConnected: false }, { previouslyConnected: true }]);
    } finally {
        await teardown(ws);
    }
});

for (const [how, fail] of [
    ['closed before opening', (ws, socket) => { dropSocket(socket); ws.connect(); }],
    ['errored before opening', (ws, socket) => { socket.readyState = FakeSocket.CLOSED; socket.onerror(); ws.connect(); }],
    ['replaced while still closing', (ws, socket) => { socket.readyState = FakeSocket.CLOSING; ws.connect(); }],
]) {
    test(`an attempt ${how} puts failedSetup on the first open, for a room mounted or hidden meanwhile too`, async () => {
        installEnv([{ body: { sha: 'abc' } }]);
        const ws = new WS('ws://unused');
        const late = [];
        const hidden = [];
        try {
            ws.connect();
            fail(ws, FakeSocket.instances[0]);
            const [ended, next] = FakeSocket.instances;
            // Both rooms subscribe through their own socket view after the failure: neither heard its `close`.
            roomSocket(ws).on('open', (event) => late.push(event));
            const away = roomSocket(ws);
            away.on('open', (event) => hidden.push(event));
            away.hold();  // a hidden window keeps the open and replays it on show
            ended.onopen();  // the ended attempt's late open says nothing
            assert.deepStrictEqual(late, []);
            openSocket(next);
            assert.deepStrictEqual(hidden, []);
            away.release();
            const afterFailure = { previouslyConnected: false, failedSetup: true };
            assert.deepStrictEqual([late, hidden], [[afterFailure], [afterFailure]]);
            await settle();
            dropSocket(next);
            ws.connect();
            openSocket(FakeSocket.instances[2]);
            assert.deepStrictEqual(late, [afterFailure, { previouslyConnected: true }]);
        } finally {
            await teardown(ws);
        }
    });
}

// ---------------------------------------------------------------------------
// _scheduleUiRecovery: probe decisions, fuse, race bail, queue survival.
// ---------------------------------------------------------------------------

test('healthy same-SHA probes reconnect in place; the fuse reloads exactly on the Nth probe', async () => {
    const env = installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'fuse reload');
        // The fuse fired on the Nth probe — earlier healthy probes kept the page.
        assert.equal(env.fetchCalls(), RECOVERY_HEALTHY_PROBE_LIMIT);
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/);
    } finally {
        await teardown(ws);
    }
});

test('the healing reload waits while a setup form stands; a page that changed does not', async () => {
    let standing = true;
    const env = installEnv([{ body: { sha: 'abc' } }]);
    const real = globalThis.document;
    globalThis.document = { ...real, querySelector: (selector) => (selector === '.onboarding-frame' && standing ? {} : real?.querySelector?.(selector) ?? null) };
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._recoveryHealthyProbes = RECOVERY_HEALTHY_PROBE_LIMIT;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() >= 1 && ws._recoveryHealthyProbes > RECOVERY_HEALTHY_PROBE_LIMIT, 'a healthy probe');
        assert.deepEqual(env.replaced, [], 'the typed form stays');
        standing = false;
        ws._clearUiRecoveryTimer();
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'the reload once the form is gone');
        standing = true;
        env.replaced.length = 0;
        ws._lastSha = 'old';
        ws._clearUiRecoveryTimer();
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'a changed page is taken at once');
    } finally {
        await teardown(ws);
        globalThis.document = real;
    }
});

test('a failed probe resets the consecutive healthy count', async () => {
    const env = installEnv([
        { body: { sha: 'abc' } },
        { body: { sha: 'abc' } },
        { ok: false },
        { body: { sha: 'abc' } },
    ]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'fuse reload after reset');
        // Two healthy, one failed (reset), then a fresh full run of healthy probes.
        assert.equal(env.fetchCalls(), 3 + RECOVERY_HEALTHY_PROBE_LIMIT);
    } finally {
        await teardown(ws);
    }
});

test('a recovery probe seeing a changed SHA reloads immediately', async () => {
    const env = installEnv([{ body: { sha: 'def' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'sha-change reload');
        assert.equal(env.fetchCalls(), 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
    } finally {
        await teardown(ws);
    }
});

test('a recovery probe with a missing SHA after a connection reloads as unknown', async () => {
    const env = installEnv([{ body: {} }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'sha-unknown reload');
        assert.equal(env.fetchCalls(), 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-unknown/);
    } finally {
        await teardown(ws);
    }
});

test('a probe resolving after the socket reopened bails without reloading or re-arming', async () => {
    const env = installEnv([]);
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    env.setFetch(async () => {
        await gate;
        // A changed SHA that would reload were the bail missing.
        return { ok: true, json: async () => ({ sha: 'zzz' }) };
    });
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() === 1, 'probe dispatched');
        ws.ws = { readyState: FakeSocket.OPEN };
        release();
        await settle();
        assert.equal(env.replaced.length, 0);
        await settle();
        assert.equal(env.fetchCalls(), 1, 'a bailed probe must not re-arm recovery');
    } finally {
        await teardown(ws);
    }
});

test('the fuse fires at most once per disconnect episode and resets on reconnect', async () => {
    const env = installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';

        // Episode 1: fuse fires once.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'first fuse');

        // Still down, recovery re-armed by the reconnect cycle: healthy probes
        // continue but the episode fuse stays latched.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        const seen = env.fetchCalls();
        await waitFor(
            () => env.fetchCalls() >= seen + RECOVERY_HEALTHY_PROBE_LIMIT + 2,
            'post-fuse probes',
        );
        assert.equal(env.replaced.length, 1, 'the fuse must not fire twice in one episode');

        // Successful reconnect ends the episode.
        ws.ws = { readyState: FakeSocket.OPEN };
        await settle(6);
        ws.ws = null;
        ws.connect();
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        await settle();
        assert.equal(env.replaced.length, 1, 'a same-SHA reconnect must not reload');

        // Episode 2 after a fresh disconnect: the fuse is armed again AND the
        // healthy counter restarted from zero — the episode must consume a
        // full run of healthy probes before its own fuse (pins the onopen
        // counter reset).
        const episode2Base = env.fetchCalls();
        ws.ws = null;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 2, 'second-episode fuse');
        assert.ok(
            env.fetchCalls() - episode2Base >= RECOVERY_HEALTHY_PROBE_LIMIT,
            'episode 2 fired its fuse without a full run of healthy probes',
        );
    } finally {
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// In-flight probe gating: at most one recovery probe chain per episode.
// ---------------------------------------------------------------------------

test('arm attempts while a probe hangs in flight dispatch no extra probe', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => {
        releases.push(() => resolve({ ok: true, json: async () => ({ sha: 'abc' }) }));
    }));
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() === 1, 'first probe dispatched');
        // send()/_scheduleReconnect would re-arm during the hung probe: gated.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await settle(8);
        assert.equal(env.fetchCalls(), 1, 'no second probe while one is in flight');
        releases.shift()();
        // The single chain resumes with exactly one follow-up probe.
        await waitFor(() => env.fetchCalls() === 2, 'chain resumed after resolution');
        await settle(4);
        assert.equal(env.fetchCalls(), 2, 'still one chain after the resolution');
        assert.equal(env.replaced.length, 0);
    } finally {
        while (releases.length) releases.shift()();
        await teardown(ws);
    }
});

test('hung probes cannot multi-count the healthy fuse', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => {
        releases.push(() => resolve({ ok: true, json: async () => ({ sha: 'abc' }) }));
    }));
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        for (let i = 0; i < RECOVERY_HEALTHY_PROBE_LIMIT; i += 1) {
            await waitFor(() => env.fetchCalls() === i + 1, `probe ${i + 1} dispatched`);
            // Spam arm attempts while the probe hangs — none may stack.
            ws._scheduleUiRecovery('socket-disconnect', 0);
            ws._scheduleUiRecovery('socket-disconnect', 0);
            assert.equal(env.fetchCalls(), i + 1);
            releases.shift()();
            await settle(4);
        }
        // The fuse needed LIMIT distinct sequential probes — one healthy count
        // per physical probe — and fired exactly once.
        assert.equal(env.replaced.length, 1, 'fuse fired exactly once');
        assert.equal(env.fetchCalls(), RECOVERY_HEALTHY_PROBE_LIMIT);
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/);
    } finally {
        while (releases.length) releases.shift()();
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Run-from-source installs (served sha "") and probe-side SHA adoption.
// ---------------------------------------------------------------------------

test('a source install (served sha "") keeps the page on reconnect, post-open path', async () => {
    const env = installEnv([{ body: { sha: '' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 0, 'no SHA was ever provable: keep');
        assert.equal(ws._lastSha, null, 'an empty served SHA is never stored');
    } finally {
        await teardown(ws);
    }
});

test('a source install keeps on recovery probes and the fuse still heals a frozen runtime', async () => {
    // Interplay B2+B3: never-any-sha probes keep (no reload_unknown storm) and
    // store nothing; the healthy-probe fuse remains the one reload that heals
    // a frozen WebSocket runtime.
    const env = installEnv([{ body: { sha: '' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'fuse reload');
        assert.equal(env.fetchCalls(), RECOVERY_HEALTHY_PROBE_LIMIT,
            'every pre-fuse probe kept the page');
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/,
            'the reload is the runtime fuse, not a SHA decision');
        assert.equal(ws._lastSha, null);
    } finally {
        await teardown(ws);
    }
});

test('known-SHA-then-empty still reloads as unknown on the recovery probe', async () => {
    const env = installEnv([{ body: { sha: '' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'sha-unknown reload');
        assert.equal(env.fetchCalls(), 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-unknown/);
    } finally {
        await teardown(ws);
    }
});

test('a recovery probe never stores the served SHA; only the post-open refresh does', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => {
        releases.push(() => resolve({ ok: true, json: async () => ({ sha: 'X' }) }));
    }));
    const ws = new WS('ws://unused');
    try {
        // Never-connected client probing a restarted server: keep, store nothing.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() === 1, 'pre-connect probe dispatched');
        releases.shift()();
        await settle();
        assert.equal(env.replaced.length, 0);
        assert.equal(ws._lastSha, null, 'the probe must not adopt the served SHA');

        // Park the probe chain, then let the first open remember the SHA.
        ws.ws = { readyState: FakeSocket.OPEN };
        await settle(6);
        ws._clearUiRecoveryTimer();
        while (releases.length) releases.shift()();
        env.setFetch(async () => ({ ok: true, json: async () => ({ sha: 'X' }) }));
        ws._refreshStateAfterOpen(false);
        await settle();
        assert.equal(env.replaced.length, 0);
        assert.equal(ws._lastSha, 'X', 'the post-open refresh stores the served SHA');

        // A later probe seeing different assets heals the page (as base did).
        ws._wasConnected = true;
        ws.ws = null;
        env.setFetch(async () => ({ ok: true, json: async () => ({ sha: 'Y' }) }));
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'changed-SHA reload');
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
    } finally {
        while (releases.length) releases.shift()();
        await teardown(ws);
    }
});

test('keep-recovery preserves the outbound queue and the reconnect flush delivers it', async () => {
    const env = installEnv([
        { body: { sha: 'abc' } },
        { ok: false },
    ]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        const outbound = [];
        ws.on('outbound_queued', (e) => outbound.push(['queued', e.clientMessageId]));
        ws.on('outbound_sent', (e) => outbound.push(['sent', e.clientMessageId, e.queued]));

        const result = ws.send({ type: 'chat', text: 'hello' });
        assert.equal(result.status, 'queued');
        // send() armed the slow default timers; drive recovery deterministically.
        ws._clearUiRecoveryTimer();
        ws._clearReconnectTimer();
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() >= 2, 'keep probe plus follow-up');
        assert.equal(env.replaced.length, 0, 'a healthy same-SHA probe must not reload');

        const sock = ws.ws;
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        await settle();
        assert.equal(env.replaced.length, 0);
        assert.equal(sock.sent.length, 1, 'the queued message must flush on reconnect');
        const frame = JSON.parse(sock.sent[0]);
        assert.equal(frame.type, 'chat');
        assert.equal(frame.text, 'hello');
        assert.deepEqual(outbound[0], ['queued', result.clientMessageId]);
        assert.deepEqual(outbound[1], ['sent', result.clientMessageId, true]);
    } finally {
        await teardown(ws);
    }
});

test('a throwing open listener surfaces, and the version read and the queued frame still happen', async () => {
    const env = installEnv([{ body: { sha: 'def' } }]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws.send({ type: 'chat', text: 'hello' });
        ws._clearUiRecoveryTimer();
        ws._clearReconnectTimer();
        ws.on('open', () => { throw new Error('a view listener failed'); });
        ws.connect();
        const sock = ws.ws;
        sock.readyState = FakeSocket.OPEN;
        assert.throws(() => sock.onopen(), /a view listener failed/);
        await waitFor(() => env.replaced.length === 1, 'the post-open read of a changed SHA');
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
        assert.equal(JSON.parse(sock.sent[0]).text, 'hello');
    } finally {
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Disconnect-episode generations: a probe belongs to the episode it was armed
// in; a reconnect ends the episode and stale resolutions are discarded.
// ---------------------------------------------------------------------------

test('a probe hung across reconnect + second disconnect neither disarms the new episode nor acts stale', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => { releases.push(resolve); }));
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';

        // Episode 1: probe A dispatches and hangs.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() === 1, 'probe A dispatched');

        // Reconnect while A is still in flight (its post-open refresh fetch
        // also hangs — call 2).
        ws.connect();
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        await settle();

        // Second disconnect: the NEW episode must be able to arm its own
        // probe (with a global in-flight flag it would stay disarmed forever
        // while A hangs).
        ws.ws = null;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() === 3, 'new episode armed its own probe');

        // Late resolution of stale probe A: a changed SHA that would reload
        // were the generation guard missing, with the healthy counter one
        // short of the fuse so a stale healthy count would fire it.
        ws._recoveryHealthyProbes = RECOVERY_HEALTHY_PROBE_LIMIT - 1;
        releases[0]({ ok: true, json: async () => ({ sha: 'zzz' }) });
        await settle(6);
        assert.equal(env.replaced.length, 0, 'a stale probe must not reload or fire the fuse');
        assert.equal(ws._recoveryHealthyProbes, RECOVERY_HEALTHY_PROBE_LIMIT - 1,
            'a stale probe must not touch the new episode\'s counters');
        assert.equal(ws._uiRecoveryProbeInFlight, true,
            'a stale probe must not clear the newer episode\'s in-flight flag');

        // The stale resolution must not have re-armed a second chain either.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await settle(4);
        assert.equal(env.fetchCalls(), 3, 'no extra probe after the stale resolution');

        // The live probe B still owns the episode: releasing it healthy
        // same-SHA reaches the fuse threshold set above.
        releases[2]({ ok: true, json: async () => ({ sha: 'abc' }) });
        await waitFor(() => env.replaced.length === 1, 'live probe reaches the fuse');
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/);
    } finally {
        releases.forEach((release) => release({ ok: false, json: async () => ({}) }));
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Captive-portal probe responses: 200 without a parseable object body is a
// FAILED probe, never health.
// ---------------------------------------------------------------------------

test('a 200 non-JSON probe body counts as a failed probe: reset and re-arm, no reload', async () => {
    // A captive portal / interposed proxy answers 200 HTML for a remote
    // browser: with a remembered SHA the old code reloaded straight into the
    // portal, destroying queued outbound messages.
    const env = installEnv([
        { body: { sha: 'abc' } },
        { body: { sha: 'abc' } },
        { badJson: true },
        { body: { sha: 'abc' } },
    ]);
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'fuse reload after the portal reset');
        // Two healthy, the portal response (failed → counter reset), then a
        // fresh full run of healthy probes before the fuse. Had the portal
        // response counted as healthy, the reload would have come earlier and
        // with a sha-unknown reason.
        assert.equal(env.fetchCalls(), 3 + RECOVERY_HEALTHY_PROBE_LIMIT);
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/,
            'the only reload is the runtime fuse, never a portal-driven SHA decision');
    } finally {
        await teardown(ws);
    }
});

test('a 200 probe whose JSON body is not an object is equally a failed probe', async () => {
    const env = installEnv([]);
    env.setFetch(async () => ({ ok: true, json: async () => 'signin required' }));
    const ws = new WS('ws://unused');
    try {
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() >= RECOVERY_HEALTHY_PROBE_LIMIT + 2,
            'probe chain keeps re-arming');
        assert.equal(env.replaced.length, 0, 'non-object bodies must never reload');
        assert.equal(ws._recoveryHealthyProbes, 0, 'failed probes keep the counter at zero');
    } finally {
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Post-open refresh socket scoping: a stale fetch must not overwrite _lastSha
// or reload after the connection cycled (mirror of the probe's OPEN bail).
// ---------------------------------------------------------------------------

test('a post-open refresh resolving after the connection cycled neither stores nor reloads', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => { releases.push(resolve); }));
    const ws = new WS('ws://unused');
    try {
        // First-open refresh dispatches against socket 1 and hangs.
        const socket1 = { readyState: FakeSocket.OPEN };
        ws.ws = socket1;
        ws._refreshStateAfterOpen(false);
        await waitFor(() => env.fetchCalls() === 1, 'refresh dispatched');

        // The connection cycles: a newer socket owns reconciliation now.
        ws.ws = { readyState: FakeSocket.OPEN };
        releases[0]({ ok: true, json: async () => ({ sha: 'stale' }) });
        await settle();
        assert.equal(ws._lastSha, null, 'a stale refresh must not adopt the served SHA');
        assert.equal(env.replaced.length, 0);

        // Same for a reconnect refresh that would otherwise reload.
        ws._wasConnected = true;
        ws._lastSha = 'abc';
        const socket3 = ws.ws;
        ws._refreshStateAfterOpen(true);
        await waitFor(() => env.fetchCalls() === 2, 'reconnect refresh dispatched');
        assert.equal(ws.ws, socket3);
        ws.ws = { readyState: FakeSocket.OPEN };
        releases[1]({ ok: true, json: async () => ({ sha: 'zzz' }) });
        await settle();
        assert.equal(env.replaced.length, 0, 'a stale refresh must not reload the page');
        assert.equal(ws._lastSha, 'abc');
    } finally {
        releases.forEach((release) => release({ ok: false, json: async () => ({}) }));
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Page ownership: who refreshes this page when the core behind it changes.
// `served_ui` is the interface the core serves; the marker is the core's
// per-response stamp on its own built-in page.
// ---------------------------------------------------------------------------

const SHA_CASES = [[null, 'abc', false], ['abc', 'abc', true], ['abc', 'def', true], ['abc', undefined, true],
    ['abc', '', true], [null, '', true], [null, 'abc', true], ['abc', 12345, true]];

test('an old core (no served_ui) keeps the exact SHA decision on every page, marked or not', () => {
    for (const [prev, sha, connected] of SHA_CASES) {
        for (const marked of [true, false]) {
            assert.equal(decideServedPage(prev, sha === undefined ? {} : { sha }, connected, marked),
                decide(prev, sha, connected), `prev=${prev} sha=${sha} connected=${connected} marked=${marked}`);
        }
    }
    for (const body of [undefined, null, 'portal text']) assert.equal(decideServedPage('abc', body, true, false), 'reload_unknown');
});

test('the core\'s own page keeps the SHA decision while built-in is served, a refused directory included', () => {
    for (const [prev, sha, connected] of SHA_CASES) {
        for (const servedUi of [{ source: 'builtin' }, { source: 'builtin', error: 'no index.html' }]) {
            assert.equal(decideServedPage(prev, { sha, served_ui: servedUi }, connected, true), decide(prev, sha, connected));
        }
    }
});

test('the core\'s own page reloads once into a directory or none, even on the same SHA, never before connecting', () => {
    for (const servedUi of [{ source: 'directory' }, { source: 'none' }, null, {}]) {
        assert.equal(decideServedPage('abc', { sha: 'abc', served_ui: servedUi }, true, true), 'reload_source');
        assert.equal(decideServedPage(null, { sha: 'abc', served_ui: servedUi }, false, true), 'keep', 'a fresh page cannot loop');
    }
});

test('an unmarked page under a new core owns its refresh: core changes never reload it', () => {
    for (const servedUi of [{ source: 'builtin' }, { source: 'directory' }, { source: 'none' }, null]) {
        for (const sha of ['def', '', undefined, 12345]) {
            assert.equal(decideServedPage('abc', { sha, served_ui: servedUi }, true, false), 'keep');
        }
    }
});

test('the core\'s own page compares the built-in revision, an explicit unknown included; `sha` only without the field', () => {
    for (const [prev, revision, connected] of SHA_CASES.filter(([, value]) => value !== undefined)) {
        for (const sha of ['abc', 'def', '']) {  // the checkout's, deliberately apart from the page's own signal
            assert.equal(decideServedPage(prev, { sha, served_ui: { source: 'builtin', revision } }, connected, true),
                decide(prev, revision, connected), `prev=${prev} revision=${revision} sha=${sha}`);
        }
    }
    assert.equal(decideServedPage('abc', { sha: 'def', served_ui: { source: 'builtin', revision: 'abc' } }, true, false), 'keep');
    assert.equal(decideServedPage('abc', { sha: 'abc', served_ui: { source: 'directory', revision: 'abc' } }, true, true), 'reload_source');
});

const markedDocument = (content = 'core') => ({
    getElementById: () => null,
    querySelector: (selector) => (selector === 'meta[name="ouroboros-ui-owner"]' && content !== null
        ? { getAttribute: (name) => (name === 'content' ? content : null) } : null),
});

test('only the exact core marker claims the page', () => {
    assert.equal(pageOwnedByCore(markedDocument('core')), true);
    for (const doc of [markedDocument('Core'), markedDocument(''), markedDocument(null), { getElementById: () => null }, undefined]) {
        assert.equal(pageOwnedByCore(doc), false);
    }
});

test('post-open: the marked page reloads once into the newly selected interface; the first open keeps', async () => {
    const env = installEnv([{ body: { sha: 'abc', served_ui: { source: 'builtin' } } }]);
    globalThis.document = markedDocument();
    const ws = new WS('ws://unused');
    try {
        ws._refreshStateAfterOpen(false);
        await settle();
        assert.equal(ws._lastSha, 'abc');
        env.setFetch(async () => ({ ok: true, status: 200, json: async () => ({ sha: 'abc', served_ui: { source: 'directory' } }) }));
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 1);
        assert.match(env.replaced[0], /_ouro_reason=ui-source/);
    } finally {
        await teardown(ws);
    }
});

test('post-open: the marked page remembers and compares its own revision while the checkout SHA differs from it', async () => {
    const env = installEnv([{ body: { sha: 'old', served_ui: { source: 'builtin', revision: 'ui1' } } }]);
    globalThis.document = markedDocument();
    const ws = new WS('ws://unused');
    const answer = async (body) => {
        env.setFetch(async () => ({ ok: true, status: 200, json: async () => body }));
        ws._refreshStateAfterOpen(true);
        await settle();
    };
    try {
        ws._refreshStateAfterOpen(false);
        await settle();
        assert.equal(ws._lastSha, 'ui1');
        await answer({ sha: 'moved', served_ui: { source: 'builtin', revision: 'ui1' } });
        assert.deepEqual(env.replaced, [], 'a checkout that serves no built-in file is no reload');
        assert.equal(ws._lastSha, 'ui1');
        await answer({ sha: 'moved', served_ui: { source: 'builtin', revision: 'ui2' } });
        assert.match(env.replaced.at(-1), /_ouro_reason=sha-change/, 'new files under an unmoved stamp reload');
        await answer({ sha: 'moved', served_ui: { source: 'builtin', revision: '' } });
        assert.match(env.replaced.at(-1), /_ouro_reason=sha-unknown/, 'a known revision that became unknown');
    } finally {
        await teardown(ws);
    }
});

test('post-open: an explicit unknown revision never borrows the checkout SHA, whatever it does', async () => {
    const env = installEnv([{ body: { sha: 'abc', served_ui: { source: 'builtin', revision: '' } } }]);
    globalThis.document = markedDocument();
    const ws = new WS('ws://unused');
    try {
        ws._refreshStateAfterOpen(false);
        await settle();
        assert.equal(ws._lastSha, null);
        env.setFetch(async () => ({ ok: true, status: 200, json: async () => ({ sha: 'def', served_ui: { source: 'builtin', revision: '' } }) }));
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.deepEqual(env.replaced, []);
        assert.equal(ws._lastSha, null);
    } finally {
        await teardown(ws);
    }
});

test('recovery: the probe decides on the built-in revision, not on the checkout SHA', async () => {
    const env = installEnv([{ body: { sha: 'abc', served_ui: { source: 'builtin', revision: 'ui2' } } }]);
    globalThis.document = markedDocument();
    const ws = new WS('ws://unused');
    try {
        Object.assign(ws, { _wasConnected: true, _lastSha: 'abc' });
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'revision reload');
        assert.equal(env.fetchCalls(), 1);
        assert.match(env.replaced[0], /_ouro_reason=sha-change/);
    } finally {
        await teardown(ws);
    }
});

test('post-open: an unmarked page under a new core stays on a changed SHA and remembers it', async () => {
    const env = installEnv([{ body: { sha: 'def', served_ui: { source: 'builtin', revision: 'ui9' } } }]);
    const ws = new WS('ws://unused');
    try {
        ws._lastSha = 'abc';
        ws._refreshStateAfterOpen(true);
        await settle();
        assert.equal(env.replaced.length, 0, 'the custom or external host owns its assets');
        assert.equal(ws._lastSha, 'def', 'kept for a later old-core compare');
    } finally {
        await teardown(ws);
    }
});

test('recovery: the marked page reloads into a new interface; the healthy-socket fuse is unaffected on an unmarked one', async () => {
    let env = installEnv([{ body: { sha: 'abc', served_ui: { source: 'none' } } }]);
    globalThis.document = markedDocument();
    let ws = new WS('ws://unused');
    try {
        Object.assign(ws, { _wasConnected: true, _lastSha: 'abc' });
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'source reload');
        assert.equal(env.fetchCalls(), 1);
        assert.match(env.replaced[0], /_ouro_reason=ui-source/);
    } finally {
        await teardown(ws);
    }
    env = installEnv([{ body: { sha: 'def', served_ui: { source: 'none' } } }]);
    ws = new WS('ws://unused');
    try {
        Object.assign(ws, { _wasConnected: true, _lastSha: 'abc' });
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'fuse reload');
        assert.equal(env.fetchCalls(), RECOVERY_HEALTHY_PROBE_LIMIT);
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/);
    } finally {
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// Signed out: the gate refuses the socket before accepting it, so the browser
// reports only an ordinary close; the state probe's 401 is the legible fact.
// An open socket whose sign-in ends is closed with a code of its own.
// ---------------------------------------------------------------------------

test('a socket closed because the sign-in ended asks once at once; only a 401 leaves, and any other close waits', async () => {
    const signedOut = { ok: false, status: 401, body: { error: 'Authentication required.' } };
    for (const [code, answer, asked, left] of [
        [SIGNED_OUT_CODE, signedOut, 1, ['/auth/login?next=%2F']],
        [SIGNED_OUT_CODE, { ok: false, status: 503, body: {} }, 1, []],  // the bridge has no address just now
        [SIGNED_OUT_CODE, { body: { sha: 'abc' } }, 1, []],  // signed in again from another window
        [SIGNED_OUT_CODE, { reject: true }, 1, []],
        [1006, signedOut, 0, []],
    ]) {
        const env = installEnv([answer]);
        const ws = new WS('ws://unused');
        try {
            ws.connect();
            const [socket] = FakeSocket.instances;
            socket.onclose({ code });
            await settle(12);
            socket.onclose({ code: SIGNED_OUT_CODE });  // an ended socket's late event asks nothing more
            await settle(6);
            assert.deepEqual([env.fetchCalls(), env.replaced], [asked, left], `${code} ${JSON.stringify(answer)}`);
        } finally {
            await teardown(ws);
        }
    }
});

test('a 401 recovery probe hands over to the gate sign-in once and stops probing', async () => {
    const env = installEnv([{ ok: false, status: 401, body: { error: 'Authentication required.' } }]);
    globalThis.window.location.href = 'http://127.0.0.1:8000/?_ouro_refresh=9&_ouro_reason=sha-change&room=2#settings';
    const ws = new WS('ws://unused');
    try {
        Object.assign(ws, { _wasConnected: true, _lastSha: 'abc' });
        ws._pendingMessages.push({ type: 'chat', text: 'queued', client_message_id: 'msg-1' });
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'sign-in handoff');
        await settle(6);
        assert.deepEqual(env.replaced, ['/auth/login?next=%2F%3Froom%3D2%23settings']);
        assert.equal(env.fetchCalls(), 1, 'no further probe after the handoff');
        assert.equal(ws._uiRecoveryProbeInFlight, false);
        assert.equal(ws._uiRecoveryTimer, null);
        assert.equal(ws._pendingMessages.length, 1, 'nothing queued is sent on the way out');
    } finally {
        await teardown(ws);
    }
});

test('a 401 probe hands over without a previous connection too; other refusals keep probing', async () => {
    const env = installEnv([{ ok: false, status: 401 }]);
    const ws = new WS('ws://unused');
    try {
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'handoff without a previous connection');
        assert.match(env.replaced[0], /^\/auth\/login\?next=/);
    } finally {
        await teardown(ws);
    }
    for (const status of [403, 404, 502]) {
        const other = installEnv([{ ok: false, status }]);
        const probe = new WS('ws://unused');
        try {
            Object.assign(probe, { _wasConnected: true, _lastSha: 'abc' });
            probe._scheduleUiRecovery('socket-disconnect', 0);
            await waitFor(() => other.fetchCalls() >= 3, `HTTP ${status} re-arms`);
            assert.deepEqual(other.replaced, [], `HTTP ${status} is not a sign-in`);
        } finally {
            await teardown(probe);
        }
    }
});

test('a 401 that resolves after the socket reopened, or in a dead episode, is discarded', async () => {
    const env = installEnv([]);
    const releases = [];
    env.setFetch(() => new Promise((resolve) => { releases.push(resolve); }));
    const ws = new WS('ws://unused');
    const refused = { ok: false, status: 401, json: async () => ({}) };
    try {
        ws._wasConnected = true;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => releases.length === 1, 'probe in flight');
        ws.ws = { readyState: FakeSocket.OPEN };
        releases[0](refused);
        await settle(6);
        assert.deepEqual(env.replaced, [], 'the reopened socket proves the session');
        ws.ws = null;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => releases.length === 2, 'second probe in flight');
        ws._recoveryEpisode += 1;
        releases[1](refused);
        await settle(6);
        assert.deepEqual(env.replaced, [], 'a stale episode decides nothing');
    } finally {
        releases.forEach((release) => release({ ok: false, status: 500, json: async () => ({}) }));
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// The server answers while the socket stays down: an observation for the
// room's status (never a cause: a handshake refused before accept, a dropped
// upgrade and a frozen runtime all reach the page as the same 1006).
// ---------------------------------------------------------------------------

test('a socket attempt failing after the core answered is said; an unanswered probe, sign-in, a reload and an open end it', async () => {
    const env = installEnv([]);
    const answers = [];
    env.setFetch(() => new Promise((resolve) => { answers.push(resolve); }));
    const answer = async (script) => {
        await waitFor(() => answers.length > 0, 'a probe in flight');
        answers.shift()({ ok: script.ok !== false, status: script.status ?? 200, json: async () => script.body ?? {} });
        await settle(6);
    };
    const ws = new WS('ws://unused');
    const said = [];
    ws.on(SERVER_ANSWERS_EVENT, ({ serverAnswers }) => said.push(serverAnswers));
    const failAttempt = () => {
        ws.connect();
        FakeSocket.instances.at(-1).onclose();
        ws._clearReconnectTimer();  // the test starts every attempt itself
    };
    try {
        Object.assign(ws, { _wasConnected: true, _lastSha: 'abc', _recoveryReloadFired: true });  // the fuse stays out
        failAttempt();
        ws._clearUiRecoveryTimer();
        ws.connect();  // still under way when the core answers
        const early = FakeSocket.instances.at(-1);
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await answer({ body: { sha: 'abc' } });
        assert.deepEqual([said, ws.serverAnswersWhileDown()], [[], false], 'an answer alone proves nothing about the socket');
        early.onclose();
        ws._clearReconnectTimer();
        assert.deepEqual(said, [], 'an attempt begun before the answer may have met a core that was down');
        ws.connect();
        const slow = FakeSocket.instances.at(-1);  // begun after the first successful probe
        await answer({ body: { sha: 'abc' } });  // another success while this attempt is still connecting
        slow.onclose();
        ws._clearReconnectTimer();
        assert.deepEqual([said, ws.serverAnswersWhileDown()], [[true], true],
            'a later healthy probe must not erase the observation preceding this slow attempt');
        await answer({ ok: false, status: 502 });
        assert.deepEqual([said, ws.serverAnswersWhileDown()], [[true, false], false], 'the core no longer answers');
        failAttempt();
        assert.deepEqual(said, [true, false], 'without a new answer a failure is only Reconnecting');
        await answer({ body: { sha: 'abc' } });
        failAttempt();
        assert.deepEqual(said, [true, false, true]);
        // An open ends it with the episode (the open event re-derives every status); the opened socket's
        // later close proves nothing either.
        ws.connect();
        const opened = FakeSocket.instances.at(-1);
        opened.readyState = FakeSocket.OPEN;
        opened.onopen();
        assert.equal(ws.serverAnswersWhileDown(), false);
        opened.readyState = FakeSocket.CLOSED;
        opened.onclose();
        ws._clearReconnectTimer();
        assert.deepEqual([said, ws.serverAnswersWhileDown()], [[true, false, true], false]);
    } finally {
        while (answers.length) answers.shift()({ ok: false, status: 500, json: async () => ({}) });
        await teardown(ws);
    }
    for (const [what, script, reload] of [['sign-in', { ok: false, status: 401 }, /^\/auth\/login\?next=/],
        ['a changed build', { body: { sha: 'def' } }, /_ouro_reason=sha-change/]]) {
        const other = installEnv([]);
        const pending = [];
        other.setFetch(() => new Promise((resolve) => { pending.push(resolve); }));
        const probe = new WS('ws://unused');
        const heard = [];
        probe.on(SERVER_ANSWERS_EVENT, ({ serverAnswers }) => heard.push(serverAnswers));
        try {
            Object.assign(probe, { _wasConnected: true, _lastSha: 'abc', _serverAnswers: true, _answeredAtAttempt: 0 });
            probe._scheduleUiRecovery('socket-disconnect', 0);
            await waitFor(() => pending.length === 1, `${what}: probe in flight`);
            pending.shift()({ ok: script.ok !== false, status: script.status ?? 200, json: async () => script.body ?? {} });
            await waitFor(() => other.replaced.length === 1, `${what}: the page leaves`);
            assert.match(other.replaced[0], reload);
            assert.deepEqual(heard, [false], `${what} ends the observation before the page leaves`);
        } finally {
            while (pending.length) pending.shift()({ ok: false, status: 500, json: async () => ({}) });
            await teardown(probe);
        }
    }
});

test('a page whose socket never opened is not reloaded by the fuse; after its first open the next episode has one', async () => {
    const env = installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    try {
        // Never connected (a refused socket, or the fuse's own reload of one): the same served page, a socket that
        // stays down, and no reload every few minutes.
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.fetchCalls() >= RECOVERY_HEALTHY_PROBE_LIMIT + 3, 'probes past the limit');
        assert.deepEqual(env.replaced, []);
        // A connection ends the episode; the next one has its own fuse.
        ws.ws = { readyState: FakeSocket.OPEN };
        await settle(6);
        ws.ws = null;
        ws._clearUiRecoveryTimer();
        ws.connect();
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        await settle();
        ws.ws = null;
        ws._scheduleUiRecovery('socket-disconnect', 0);
        await waitFor(() => env.replaced.length === 1, 'the next episode\'s fuse');
        assert.match(env.replaced[0], /_ouro_reason=socket-disconnect/);
    } finally {
        await teardown(ws);
    }
});

// ---------------------------------------------------------------------------
// The serving profile of the current socket owns the chat queue.
// ---------------------------------------------------------------------------

function installProfileEnv(docScope) {
    const env = installEnv([{ body: { sha: 'abc' } }]);
    globalThis.document = {
        getElementById: () => null,
        querySelector: (sel) => (docScope && sel.includes('ouroboros-chat-preview-scope') ? { content: docScope } : null),
    };
    return env;
}

function servingProfile(socket, profile_scope) {
    socket.onmessage({ data: JSON.stringify({ type: 'connection_profile', profile_scope }) });
}

const SCOPE_A = 'a'.repeat(16);
const SCOPE_B = 'b'.repeat(16);

test('a matching socket sends chat with the document scope; controls stay independent', async () => {
    installProfileEnv(SCOPE_A);
    const ws = new WS('ws://unused');
    ws.connect();
    const sock = FakeSocket.instances.at(-1);
    sock.readyState = FakeSocket.OPEN;
    try {
        ws.send({ type: 'command', cmd: '/status' });
        assert.equal('profile_scope' in JSON.parse(sock.sent[0]), false, 'controls carry no profile claim');
        servingProfile(sock, SCOPE_A);
        assert.equal(ws.send({ type: 'chat', content: 'hi' }).status, 'sent');
        const frame = JSON.parse(sock.sent[1]);
        assert.equal(frame.profile_scope, SCOPE_A);
        assert.ok(frame.client_message_id);
    } finally { await teardown(ws); }
});

test('the same profile releases the queued chat and delivers ordinary frames on reconnect', async () => {
    const env = installProfileEnv(SCOPE_A);
    const ws = new WS('ws://unused');
    const seen = [];
    ws.on('chat', frame => seen.push(frame.content));
    try {
        ws.send({ type: 'chat', content: 'queued while down' });
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        assert.equal(ws.send({ type: 'chat', content: 'queued until profile proof' }).status, 'queued');
        assert.equal(sock.sent.length, 0);
        servingProfile(sock, SCOPE_A);
        await waitFor(() => sock.sent.length === 2, 'the matching scope released both messages');
        assert.equal(env.replaced.length, 0);
        assert.ok(sock.sent.every(frame => JSON.parse(frame).profile_scope === SCOPE_A));
        sock.onmessage({ data: JSON.stringify({ type: 'chat', content: 'same profile reply' }) });
        assert.deepEqual(seen, ['same profile reply']);
    } finally { await teardown(ws); }
});

test('a confirmed successor drops the previous profile queue and reloads a clean document', async () => {
    const env = installProfileEnv(SCOPE_A);
    const ws = new WS('ws://unused');
    const dropped = [];
    ws.on('outbound_dropped', (d) => dropped.push(d));
    try {
        ws.send({ type: 'chat', content: 'old profile words' });
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        servingProfile(sock, SCOPE_B);
        await waitFor(() => env.replaced.length === 1, 'reload on the profile change');
        assert.match(env.replaced[0], /_ouro_reason=profile-change/);
        assert.equal(sock.sent.length, 0, 'nothing of the old profile was sent into the new one');
        assert.equal(ws._pendingMessages.length, 0, 'the queue was dropped, not kept');
        assert.equal(dropped.length, 1);
        assert.ok(dropped[0].clientMessageId, 'each dropped message is announced by its id');
    } finally {
        await teardown(ws);
    }
});

test('a page that proves no profile scope flushes on open without any index read', async () => {
    const env = installEnv([{ body: { sha: 'abc' } }]);  // document without the meta: no querySelector hit
    let rootReads = 0;
    env.setFetch(async (url) => {
        if (String(url) === '/') { rootReads += 1; return { ok: true, text: async () => '' }; }
        return { ok: true, json: async () => ({ sha: 'abc' }) };
    });
    const ws = new WS('ws://unused');
    try {
        ws.send({ type: 'chat', content: 'q' });
        const sock = FakeSocket.instances.at(-1);
        sock.readyState = FakeSocket.OPEN;
        sock.onopen();
        await waitFor(() => sock.sent.length === 1, 'flushed immediately');
        assert.equal(rootReads, 0, 'no profile read without a document scope');
        assert.equal('profile_scope' in JSON.parse(sock.sent[0]), false, 'no claim invented');
        assert.equal(env.replaced.length, 0);
    } finally {
        await teardown(ws);
    }
});

test('the replacement socket uses its own scope, not a late frame from the previous socket', async () => {
    installProfileEnv(SCOPE_A);
    const ws = new WS('ws://unused');
    try {
        assert.equal(ws.canShowSavedProfile(), true, 'the fresh document is eligible from serving metadata');
        ws.connect();
        const first = FakeSocket.instances.at(-1);
        first.readyState = FakeSocket.OPEN;
        servingProfile(first, SCOPE_A);
        first.readyState = FakeSocket.CLOSED;
        first.onclose();
        assert.equal(ws.canShowSavedProfile(), false, 'disconnect ends preview eligibility');
        ws.connect();
        const next = FakeSocket.instances.at(-1);
        next.readyState = FakeSocket.OPEN;
        ws.send({ type: 'chat', content: 'after reconnect' });
        servingProfile(first, SCOPE_A);
        assert.equal(next.sent.length, 0);
        assert.equal(ws.canShowSavedProfile(), false, 'the new socket still owes its own proof');
        servingProfile(next, SCOPE_A);
        assert.equal(next.sent.length, 1);
        assert.equal(ws.canShowSavedProfile(), true, 'the current matching socket restores preview eligibility');
    } finally { await teardown(ws); }
});

// ---------------------------------------------------------------------------
// The silence watchdog: its close names itself to the core (gateway/ws.py).
// ---------------------------------------------------------------------------

// A hand-driven watchdog: the interval callback, the clock and a hidden page's wait are the test's, everything
// else is the real WS. A cleared interval never ticks again. The one timer a tick itself starts is that wait:
// captured, run only by `grace(at)`.
function watchdogHarness({ hidden = false, refuse = 0 } = {}) {
    const saved = {
        setInterval: globalThis.setInterval, clearInterval: globalThis.clearInterval,
        setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout, now: Date.now,
    };
    const clock = { now: 1_000_000 };
    const ticks = [];
    const graces = [];
    globalThis.setInterval = (fn, ms) => { ticks.push({ fn, ms, cleared: false }); return ticks.length; };
    globalThis.clearInterval = (id) => { if (ticks[id - 1]) ticks[id - 1].cleared = true; };
    globalThis.clearTimeout = (handle) => {
        if (graces.includes(handle)) handle.cleared = true;
        else saved.clearTimeout(handle);
    };
    Date.now = () => clock.now;
    globalThis.document = { getElementById: () => null, hidden, visibilityState: hidden ? 'hidden' : 'visible' };
    const ws = new WS('ws://unused');
    ws.connect();
    const socket = FakeSocket.instances.at(-1);
    socket.closes = [];
    socket.close = (...args) => {
        socket.closes.push(args);
        if (socket.closes.length <= refuse) throw new SyntaxError('refused by this runtime');
    };
    socket.readyState = FakeSocket.OPEN;
    socket.onopen();
    const tick = (at) => {
        clock.now = at;
        globalThis.setTimeout = (fn, ms) => {
            const wait = { fn, ms, cleared: false };
            graces.push(wait);
            return wait;
        };
        const interval = ticks.at(-1);
        try { if (!interval.cleared) interval.fn(); } finally { globalThis.setTimeout = saved.setTimeout; }
    };
    // The page runs a wait's callback at `at` (the newest by default; a cleared one only to prove its own guard).
    const grace = (at, wait = graces.at(-1)) => { clock.now = at; wait.fn(); };
    const frame = (at) => { clock.now = at; socket.onmessage({ data: JSON.stringify({ type: 'heartbeat' }) }); };
    const restore = () => {
        globalThis.setInterval = saved.setInterval;
        globalThis.clearInterval = saved.clearInterval;
        globalThis.clearTimeout = saved.clearTimeout;
        Date.now = saved.now;
    };
    return { ws, socket, clock, ticks, graces, tick, grace, frame, restore };
}

function reasonFields(reason) {
    return Object.fromEntries(reason.split(' ').map(token => token.split('=')));
}

test('the watchdog closes a silent socket with its code and a reason naming silence, tick gap and visibility', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    const closes = [];
    h.ws.on('close', () => closes.push(true));
    try {
        assert.equal(h.ticks.at(-1).ms, 10000);
        h.tick(1_010_000);
        h.tick(1_020_000);
        assert.deepEqual(h.socket.closes, [], 'twenty silent seconds close nothing');
        assert.equal(h.graces.length, 0, 'and start no wait');
        h.tick(1_110_000);  // the page's timers were suspended for 90 s
        assert.deepEqual(h.socket.closes, [], 'a hidden page that woke does not close by its clock');
        assert.deepEqual(h.graces.map(wait => wait.ms), [2000], 'it waits once for frames already received');
        h.grace(1_112_000);  // on time: the page stayed awake through the wait and nothing arrived
        assert.equal(h.socket.closes.length, 1);
        const [code, reason] = h.socket.closes[0];
        assert.equal(code, WATCHDOG_CLOSE_CODE);
        assert.equal(WATCHDOG_CLOSE_CODE, 4408);
        assert.ok(new TextEncoder().encode(reason).length <= 123, reason);
        // The silence at the verdict; the tick gap that started the wait.
        assert.deepEqual(reasonFields(reason), { silent_ms: '112000', tick_gap_ms: '90000', hidden: '1' });
        // Recovery is unchanged: the browser's close event enters the ordinary reconnect path.
        h.socket.readyState = FakeSocket.CLOSED;
        h.socket.onclose();
        assert.deepEqual(closes, [true]);
        assert.equal(h.ticks[0].cleared, true, 'the close of the current socket disarms its watchdog');
        assert.notEqual(h.ws._reconnectTimer, null, 'a reconnect is scheduled as before');
        assert.equal(h.ws.reconnectDelay, 1500, 'with the same backoff');
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a hidden page that woke into silence keeps a socket that hands over a frame within its wait', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);  // suspended 70 s: this tick runs before the frames received meanwhile
        assert.deepEqual(h.socket.closes, [], 'no close at the tick');
        assert.equal(h.graces.length, 1);
        h.frame(1_070_400);  // the page's next turn dispatches a buffered heartbeat
        h.grace(1_072_000);
        assert.deepEqual(h.socket.closes, [], 'a socket that handed over a frame stays');
        h.tick(1_080_000);
        assert.equal(h.graces.length, 1, 'ten seconds after that frame there is nothing to wait for');
        assert.deepEqual(h.socket.closes, []);
        assert.equal(h.ws.ws, h.socket);
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test("a frame stamped in the wake tick's own millisecond keeps the socket", async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);
        h.frame(1_070_000);  // the first buffered frame runs in the same burst as the overdue tick
        h.grace(1_072_000);
        assert.deepEqual(h.socket.closes, [], 'a frame since the wake, that millisecond included, keeps it');
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a page shown during the wait closes a silent socket with hidden=0 at the verdict', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);  // hidden: the tick waits
        Object.assign(globalThis.document, { hidden: false, visibilityState: 'visible' });  // shown before the verdict
        h.grace(1_072_000);  // nothing arrived
        assert.equal(h.socket.closes.length, 1);
        assert.deepEqual(reasonFields(h.socket.closes[0][1]), { silent_ms: '72000', tick_gap_ms: '70000', hidden: '0' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a hidden page whose wait itself ran late leaves the verdict to the next tick, which waits again', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);
        h.grace(1_130_000);  // the page slept again before the wait could run: far more than one grace late
        assert.deepEqual(h.socket.closes, [], 'a late wait does not judge');
        h.tick(1_130_000);  // the next tick, on the same wake: still hidden and still silent
        assert.equal(h.graces.length, 2, 'it waits again');
        h.frame(1_130_500);  // then the page reads the frames that had waited for it
        h.grace(1_132_000);
        assert.deepEqual(h.socket.closes, [], 'the socket was alive');
        h.tick(1_180_000);  // silent again after the next sleep, and this time nothing comes
        h.grace(1_184_000);  // at most one grace late still judges: a dead socket is caught
        assert.equal(h.socket.closes.length, 1);
        assert.equal(h.socket.closes[0][0], WATCHDOG_CLOSE_CODE);
        assert.deepEqual(reasonFields(h.socket.closes[0][1]), { silent_ms: '53500', tick_gap_ms: '50000', hidden: '1' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test("a second overdue wait with no frame since the first one's wake closes, assuming frames could arrive between them", async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        // A runtime that throttles only a hidden page's timers runs every wait about a minute late,
        // while messages keep arriving on time: here none arrives.
        h.tick(1_070_000);
        h.grace(1_130_000);
        assert.deepEqual(h.socket.closes, [], 'one late wait proves nothing');
        h.tick(1_130_000);
        h.grace(1_190_000);
        assert.equal(h.socket.closes.length, 1, 'the second, with nothing since the first one woke, closes');
        assert.equal(h.socket.closes[0][0], WATCHDOG_CLOSE_CODE);
        assert.deepEqual(reasonFields(h.socket.closes[0][1]), { silent_ms: '190000', tick_gap_ms: '60000', hidden: '1' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a frame between two late waits makes the second count as a first', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);
        h.grace(1_130_000);  // late, nothing yet
        h.frame(1_131_000);  // then the page read a frame after all
        h.tick(1_180_000);  // silent again for 49 s
        assert.equal(h.graces.length, 2);
        h.grace(1_240_000);  // late, nothing since this wake
        assert.deepEqual(h.socket.closes, [], 'the frame answered the earlier late wait: this one is a first');
        h.tick(1_240_000);
        h.grace(1_300_000);  // late, nothing since the previous late wait woke
        assert.equal(h.socket.closes.length, 1);
        assert.deepEqual(reasonFields(h.socket.closes[0][1]), { silent_ms: '169000', tick_gap_ms: '60000', hidden: '1' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a new socket does not inherit an unproven wake from the socket before it', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);
        h.grace(1_130_000);  // late and frameless: unproven
        h.socket.readyState = FakeSocket.CLOSED;
        h.socket.onclose();
        assert.equal(h.ws._watchdogUnprovenWake, null, 'the close forgets it');
        h.ws.connect();
        const next = FakeSocket.instances.at(-1);
        next.closes = [];
        next.close = (...args) => { next.closes.push(args); };
        next.readyState = FakeSocket.OPEN;
        next.onopen();
        h.tick(1_180_000);  // the new socket: hidden and silent for 50 s
        h.grace(1_240_000);
        assert.deepEqual(next.closes, [], "the new socket's own first late wait proves nothing");
        h.tick(1_240_000);
        h.grace(1_300_000);
        assert.equal(next.closes.length, 1, 'its own second one closes');
        assert.deepEqual(reasonFields(next.closes[0][1]), { silent_ms: '170000', tick_gap_ms: '60000', hidden: '1' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a visible page closes a silent socket at the tick, without a wait', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: false });
    try {
        h.tick(1_090_000);  // its timers were suspended for 90 s while it was shown
        assert.equal(h.graces.length, 0, 'a shown page never waits');
        assert.equal(h.socket.closes.length, 1);
        assert.equal(h.socket.closes[0][0], WATCHDOG_CLOSE_CODE);
        assert.deepEqual(reasonFields(h.socket.closes[0][1]), { silent_ms: '90000', tick_gap_ms: '90000', hidden: '0' });
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a pending wait closes nothing once its socket is gone, and hidden ticks never stack a second wait', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: true });
    try {
        h.tick(1_070_000);
        assert.equal(h.graces.length, 1);
        // The socket closes inside that wait: the close clears it, and even run on time it judges nothing.
        h.clock.now = 1_071_000;
        h.socket.readyState = FakeSocket.CLOSED;
        h.socket.onclose();
        assert.equal(h.graces[0].cleared, true, 'the close cleared the pending wait');
        h.grace(1_072_000, h.graces[0]);
        assert.deepEqual(h.socket.closes, [], 'a wait whose socket is gone closes nothing');
        // The replacement socket: the old wait never reaches it, and it gets a wait of its own.
        h.ws.connect();
        const next = FakeSocket.instances.at(-1);
        next.closes = [];
        next.close = (...args) => { next.closes.push(args); };
        next.readyState = FakeSocket.OPEN;
        next.onopen();
        h.tick(1_122_000);  // its own watchdog: hidden and silent for 50 s
        assert.equal(h.graces.length, 2, 'the new socket has its own wait');
        assert.equal(h.graces[1].cleared, false);
        h.tick(1_132_000);  // ticks while that wait is pending (its timer was held up with the page)
        h.tick(1_142_000);
        assert.equal(h.graces.length, 2, 'one wait per socket');
        assert.deepEqual(next.closes, [], 'and nothing closed it');
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a visible page reports hidden=0, and a runtime that refuses the reason still sends the code', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: false, refuse: 1 });
    try {
        h.tick(1_050_000);
        assert.equal(h.socket.closes.length, 2);
        assert.equal(reasonFields(h.socket.closes[0][1]).hidden, '0');
        assert.deepEqual(h.socket.closes[1], [WATCHDOG_CLOSE_CODE], 'the code alone still names the watchdog');
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('a socket that keeps receiving frames is never closed by the watchdog', async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness();
    try {
        for (let at = 1_000_000; at <= 1_600_000; at += 10_000) {
            if (at % 30_000 === 0) {
                h.clock.now = at;
                h.socket.onmessage({ data: JSON.stringify({ type: 'heartbeat' }) });
            }
            h.tick(at);
        }
        assert.deepEqual(h.socket.closes, [], 'ten minutes of 30 s heartbeats: no close');
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test("the socket counts as heard within the core's beat, long before the watchdog closes it", async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness();
    try {
        h.frame(1_020_000);
        const heard = [15_000, 15_001, 44_000].map(silent => { h.clock.now = 1_020_000 + silent; return h.ws.heardLately(); });
        assert.deepEqual(heard, [true, false, false]);
        h.frame(1_065_000);
        assert.equal(h.ws.heardLately(), true, 'any frame counts');
        assert.deepEqual(h.socket.closes, []);
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

test('watchdogCloseReason clamps and rounds into three bounded integers', () => {
    assert.equal(watchdogCloseReason(45000.6, -3, 0), 'silent_ms=45001 tick_gap_ms=0 hidden=0');
    // Each duration stops at the ten digits the core keeps (gateway/ws.py), so a long one is never dropped there.
    assert.equal(watchdogCloseReason(1e12, 1e12, true), 'silent_ms=9999999999 tick_gap_ms=9999999999 hidden=1');
    assert.equal(watchdogCloseReason(10_000_001_999, 9_999_999_999, true),  // a wait that crossed the boundary
        'silent_ms=9999999999 tick_gap_ms=9999999999 hidden=1');
    assert.equal(watchdogCloseReason(1e12, 1e12, true).length <= 123, true);
});

// ---------------------------------------------------------------------------
// A socket still closing when the next one starts (#4486): a dead peer holds a watchdog close for up to a minute,
// and a send (or the reconnect timer) starts the next socket meanwhile.
// ---------------------------------------------------------------------------

function closingFirstSocket(ws) {
    ws.connect();
    const first = FakeSocket.instances.at(-1);
    first.readyState = FakeSocket.OPEN;
    first.onopen();
    first.readyState = FakeSocket.CLOSING;  // closed by its watchdog, its close event not yet here
    return first;
}

for (const late of ['connecting', 'open']) {
    test(`a closing socket ends once when the next starts; its late close while the next is ${late} changes nothing`, async () => {
        installEnv([{ body: { sha: 'abc' } }]);
        const ws = new WS('ws://unused');
        const heard = [];
        ws.on('close', () => heard.push(FakeSocket.instances.length));
        try {
            const first = closingFirstSocket(ws);
            ws.connect();  // the reconnect timer's call
            const next = FakeSocket.instances.at(-1);
            assert.deepEqual(heard, [1], 'its close is heard once, before the next socket exists');
            assert.equal(ws.ws, next);
            assert.deepEqual([ws._reconnectTimer, ws._uiRecoveryTimer, ws.reconnectDelay], [null, null, 1000],
                'the next socket is the retry: none of its own, the backoff untouched');
            if (late === 'open') { next.readyState = FakeSocket.OPEN; next.onopen(); }
            first.readyState = FakeSocket.CLOSED;
            first.onerror();
            first.onclose();
            assert.deepEqual(heard, [1], 'no second close');
            assert.deepEqual([ws.ws, ws._reconnectTimer, ws.reconnectDelay], [next, null, 1000], 'and no retry');
            if (late === 'connecting') { next.readyState = FakeSocket.OPEN; next.onopen(); }
            assert.notEqual(ws._watchdogTimer, null, 'the next socket keeps its watchdog');
            assert.equal(ws.isConnected(), true);
        } finally {
            await teardown(ws);
        }
    });
}

test("the next socket's watchdog outlives the late close of the socket it replaced and closes its own silence", async () => {
    installEnv([{ body: { sha: 'abc' } }]);
    const h = watchdogHarness({ hidden: false });
    try {
        h.tick(1_050_000);  // visible and silent for 50 s
        assert.equal(h.socket.closes[0][0], WATCHDOG_CLOSE_CODE);
        h.socket.readyState = FakeSocket.CLOSING;  // a dead peer never answers the closing handshake
        h.ws.connect();
        const next = FakeSocket.instances.at(-1);
        next.closes = [];
        next.close = (...args) => { next.closes.push(args); };
        next.readyState = FakeSocket.OPEN;
        next.onopen();
        const watchdog = h.ticks.at(-1);
        h.socket.readyState = FakeSocket.CLOSED;
        h.socket.onclose();  // a minute late
        assert.equal(watchdog.cleared, false, 'the late close leaves the next watchdog armed');
        h.tick(1_100_000);  // the next socket, silent for 50 s
        assert.deepEqual(next.closes.map(([code]) => code), [WATCHDOG_CLOSE_CODE]);
    } finally {
        h.restore();
        await teardown(h.ws);
    }
});

for (const end of ['the next connect', 'its own close']) {
    test(`a close listener that sends while a socket ends by ${end} starts the one next socket after the last observer`, async () => {
        installEnv([{ body: { sha: 'abc' } }]);
        const ws = new WS('ws://unused');
        const answers = [];
        const later = [];
        ws.on('close', () => { if (!answers.length) answers.push(ws.send({ type: 'command', cmd: '/status' })); });
        ws.on('close', () => later.push([FakeSocket.instances.length, ws.ws]));
        try {
            const first = closingFirstSocket(ws);
            if (end === 'the next connect') ws.connect();
            else { first.readyState = FakeSocket.CLOSED; first.onclose(); }
            assert.deepEqual(later, [[1, null]], 'the later observer heard the end before any next socket');
            assert.equal(FakeSocket.instances.length, 2, "one next socket, the listener's own");
            assert.equal(answers[0].status, 'queued');
            const next = FakeSocket.instances.at(-1);
            assert.equal(ws.ws, next);
            next.readyState = FakeSocket.OPEN;
            next.onopen();
            assert.deepEqual(next.sent.map(frame => JSON.parse(frame).cmd), ['/status']);
        } finally {
            await teardown(ws);
        }
    });
}

test('a throwing listener of an end or its status is reported, its neighbors still hear it, the send and the retry still happen', async (t) => {
    const kept = { report: globalThis.reportError, error: console.error };
    const reported = [];
    globalThis.reportError = undefined;
    console.error = (error) => { if (/listener failed/.test(String(error?.message))) reported.push(error.message); };
    t.after(() => { globalThis.reportError = kept.report; console.error = kept.error; });
    installEnv([{ body: { sha: 'abc' } }]);
    const ws = new WS('ws://unused');
    const heard = [];
    ws.on(SERVER_ANSWERS_EVENT, () => { throw new Error('a status listener failed'); });
    ws.on(SERVER_ANSWERS_EVENT, ({ serverAnswers }) => heard.push(`answers ${serverAnswers}`));
    ws.on('close', () => { throw new Error('a view listener failed'); });
    ws.on('close', () => heard.push('close'));
    try {
        closingFirstSocket(ws);
        assert.equal(ws.send({ type: 'chat', content: 'kept' }).status, 'queued', 'the send keeps its answer');
        assert.deepEqual([reported, heard], [['a view listener failed'], ['close']]);
        const next = FakeSocket.instances.at(-1);
        next.readyState = FakeSocket.OPEN;
        next.onopen();
        assert.equal(JSON.parse(next.sent[0]).content, 'kept');
        ws._answeredAtAttempt = 0;  // the core answered before this attempt began: its end is said
        next.readyState = FakeSocket.CLOSED;
        next.onclose();
        assert.deepEqual([reported, heard], [['a view listener failed', 'a status listener failed', 'a view listener failed'],
            ['close', 'answers true', 'close']]);
        assert.notEqual(ws._reconnectTimer, null, 'an ordinary close still retries');
    } finally {
        await teardown(ws);
    }
});
