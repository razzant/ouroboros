import './fixtures/call_modules.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { openLiveConversation, liveConversationSocket } from '../modules/api_client.js';
const { CallSession, callAvailability, mediaFailure } = await import('../../skills/live_conversation/ui/call.js');
const { visionAvailability } = await import('../../skills/live_conversation/ui/call_video.js');
const { callPresentation } = await import('../../skills/live_conversation/ui/call_capsule.js');
const { DEFAULT_DEVICE_PREFS } = await import('../../skills/live_conversation/ui/call_devices.js');
const { decodeFrame, encodeFrame, encodeVideoFrame, followLevel, levelFromRms, LevelMeter, newerEpoch, pcm16, PlaybackBuffer,
    playedMilliseconds, LEVEL_CEILING_DB, LEVEL_FLOOR_DB, MAX_FRAME_PAYLOAD, MAX_VIDEO_FRAME_PAYLOAD, MAX_BUFFER_SECONDS } = await import('../../skills/live_conversation/ui/call_worklet.js');

test('PCM uses the frozen 16-byte little-endian header, signed mono samples and wrapping counters', () => {
    const wire = encodeFrame({ kind: 2, epoch: 0x1234, seq: 0xabcdef12, rate: 48000,
        stream: 0x5678, pcm: new Int16Array([-32768, -1, 0, 32767]) });
    assert.deepEqual([...new Uint8Array(wire)], [79, 67, 1, 2, 52, 18, 18, 239, 205, 171,
        128, 187, 0, 0, 120, 86, 0, 128, 255, 255, 0, 0, 255, 127]);
    assert.deepEqual(decodeFrame(wire), { kind: 2, epoch: 0x1234, seq: 0xabcdef12, rate: 48000,
        stream: 0x5678, pcm: new Int16Array([-32768, -1, 0, 32767]) });
    const wrapped = decodeFrame(encodeFrame({ epoch: 65536, seq: 2 ** 32, rate: 44100, pcm: new Int16Array() }));
    assert.equal(wrapped.epoch, 0); assert.equal(wrapped.seq, 0); assert.equal(wrapped.rate, 44100);
});

test('framing rejects bad magic, version, kind, rate, lengths and oversized audio', () => {
    for (const [index, value] of [[0, 0], [1, 0], [2, 2], [3, 0]]) {
        const wire = encodeFrame({ rate: 1, pcm: new Int16Array([1]) });
        new DataView(wire).setUint8(index, value);
        assert.throws(() => decodeFrame(wire));
    }
    assert.throws(() => decodeFrame(new ArrayBuffer(15)));
    assert.throws(() => decodeFrame(new ArrayBuffer(17)));
    assert.throws(() => encodeFrame({ rate: 0, pcm: new Int16Array() }));
    assert.throws(() => encodeFrame({ kind: 7, rate: 1, pcm: new Int16Array() }));
    assert.throws(() => encodeFrame({ rate: 1, pcm: new Int16Array(MAX_FRAME_PAYLOAD / 2 + 1) }));
    assert.equal(decodeFrame(encodeFrame({ rate: 1, pcm: new Int16Array(MAX_FRAME_PAYLOAD / 2) })).pcm.byteLength,
        MAX_FRAME_PAYLOAD);
    const zero = encodeFrame({ rate: 1, pcm: new Int16Array() });
    new DataView(zero).setUint32(10, 0, true);
    assert.throws(() => decodeFrame(zero), /sample rate/);
});

test('JPEG video uses its own bounded binary frame and format code', () => {
    const data = new Uint8Array([255, 216, 255, 1, 2]);
    const frame = decodeFrame(encodeVideoFrame({ epoch: 2, seq: 7, mime: 'image/jpeg', data }));
    assert.deepEqual(frame, { kind: 3, epoch: 2, seq: 7, mime: 'image/jpeg', data });
    assert.throws(() => encodeVideoFrame({ mime: 'image/webp', data }));
    assert.throws(() => encodeVideoFrame({ mime: 'image/jpeg', data: new Uint8Array(MAX_VIDEO_FRAME_PAYLOAD + 1) }));
    const bad = encodeVideoFrame({ mime: 'image/jpeg', data });
    new DataView(bad).setUint32(10, 9, true);
    assert.throws(() => decodeFrame(bad));
});

test('vision controls expose browser capture and explain unsupported shells', () => {
    const env = { navigator: { userAgent: 'Mac', mediaDevices: { getUserMedia() {}, getDisplayMedia() {} } } };
    assert.deepEqual([visionAvailability(env).screen, visionAvailability(env).camera], [true, true]);
    const linux = { ...env, pywebview: { api: {} }, navigator: { ...env.navigator, userAgent: 'Linux' } };
    assert.equal(visionAvailability(linux).screen, false);
    assert.match(visionAvailability(linux).reason, /Linux desktop app/);
    delete linux.pywebview;
    assert.equal(visionAvailability(linux).screen, true);
    linux.pywebview = { api: {} };  // the shell bridge arrives after the page loads
    assert.equal(visionAvailability(linux).screen, false);
    assert.equal(visionAvailability({ ...env, navigator: { mediaDevices: { getUserMedia() {} } } }).screen, false);
});

test('float capture saturates correctly and played time never rounds up unheard samples', () => {
    assert.deepEqual([-2, -1, -0.5, 0, 0.5, 1, 2, NaN].map(pcm16), [-32768, -32768, -16384, 0, 16384, 32767, 32767, 0]);
    assert.equal(playedMilliseconds(47, 48000), 0);
    assert.equal(playedMilliseconds(480, 48000), 10);
    assert.equal(playedMilliseconds(441, 44100), 10);
    assert.equal(newerEpoch(0, 65535), true);
    assert.equal(newerEpoch(65535, 0), false);
    assert.equal(newerEpoch(7, 7), false);
});

test('jitter buffer counts rendered samples per item and flush preserves only heard progress', () => {
    const reports = [];
    const buffer = new PlaybackBuffer(1000, data => reports.push(data));
    const frame = (item_id, count, epoch = 0) => ({ item_id, epoch, rate: 1000, pcm: new Int16Array(count).fill(16384) });
    buffer.push(frame('one', 20));
    const output = new Float32Array(10);
    buffer.render(output);
    assert.deepEqual([...output], Array(10).fill(0));
    assert.deepEqual(reports, []);
    buffer.push(frame('one', 30));
    buffer.render(output);
    assert.deepEqual([...output], Array(10).fill(0.5));
    buffer.flush(1);
    assert.deepEqual(reports, [{ type: 'played', item_id: 'one', played_ms: 10, played_samples: 10 }]);
    buffer.render(output);
    assert.deepEqual([...output], Array(10).fill(0));
    assert.equal(buffer.push(frame('old', 100, 0)), false);
    buffer.push(frame('two', 40, 1));
    buffer.push(frame('three', 40, 1));
    buffer.render(new Float32Array(80));
    assert.deepEqual(reports.slice(1), [{ type: 'played', item_id: 'two', played_ms: 40, played_samples: 40 },
        { type: 'played', item_id: 'three', played_ms: 40, played_samples: 40 }]);
    buffer.flush(0);
    assert.equal(buffer.epoch, 1);
});

test('short final audio drains after bounded jitter wait, and physical overflow/rate mismatch are explicit', () => {
    const reports = [];
    const buffer = new PlaybackBuffer(1000, report => reports.push(report));
    const frame = { item_id: 'short', epoch: 0, rate: 1000, pcm: new Int16Array(5).fill(32767) };
    buffer.push(frame);
    for (let i = 0; i < 4; i++) buffer.render(new Float32Array(10));
    assert.deepEqual(reports, [{ type: 'played', item_id: 'short', played_ms: 5, played_samples: 5 }]);
    assert.throws(() => buffer.push({ ...frame, rate: 16000 }), /rate/);
    buffer.push({ ...frame, pcm: new Int16Array(1000 * MAX_BUFFER_SECONDS) });
    assert.throws(() => buffer.push(frame), /buffer is full/);
});

test('a long answer arriving faster than it plays is held, not a failed call', () => {
    const buffer = new PlaybackBuffer(1000, () => {});
    const second = { item_id: 'long', epoch: 0, rate: 1000, pcm: new Int16Array(1000) };
    for (let i = 0; i < 30; i++) assert.equal(buffer.push(second), true);  // thirty seconds in one burst
    assert.equal(buffer.queued, 30000);
});

test('levels map RMS to a perceptual 0..1 with silence exactly still, and the envelope ignores the frame rate', () => {
    assert.equal(levelFromRms(0), 0);
    assert.equal(levelFromRms(NaN), 0);
    assert.equal(levelFromRms(10 ** (LEVEL_FLOOR_DB / 20)), 0);           // the floor is silence
    assert.equal(levelFromRms(10 ** ((LEVEL_FLOOR_DB - 6) / 20)), 0);     // room noise below it too
    assert.equal(levelFromRms(10 ** (LEVEL_CEILING_DB / 20)), 1);
    assert.equal(levelFromRms(1), 1);
    const speech = levelFromRms(10 ** (-30 / 20));
    assert.ok(speech > 0.6 && speech < 0.8, speech);  // quiet speech still moves the light (the curve)
    assert.ok(levelFromRms(0.01) < levelFromRms(0.05));
    // The same 200 ms at 60, 120 and 30 frames a second lands on the same envelope.
    const run = (hz) => { let value = 0; for (let i = 0; i < hz / 5; i++) value = followLevel(value, 1, 1 / hz); return value; };
    for (const hz of [120, 30]) assert.ok(Math.abs(run(hz) - run(60)) < 1e-9, hz);
    // A fast attack and a slow release.
    assert.ok(followLevel(0, 1, 0.05) > 0.6);
    assert.ok(followLevel(1, 0, 0.05) > 0.8);
    assert.equal(followLevel(0.5, 0.2, -1), 0.5);
});

test('the meter reports one window of captured and rendered RMS and stays quiet through silence', () => {
    const reports = [];
    const meter = new LevelMeter(100, report => reports.push(report));
    const quantum = (value, n = 50) => new Float32Array(n).fill(value);
    meter.measure(quantum(0.5), quantum(0), false, 1);
    assert.equal(reports.length, 0);  // half a window
    meter.measure(quantum(0.5), quantum(0.25), true, 2);
    assert.equal(reports.length, 1);
    assert.equal(reports[0].type, 'level');
    assert.ok(Math.abs(reports[0].mic - 0.5) < 1e-6);
    assert.ok(Math.abs(reports[0].out - Math.sqrt(0.25 * 0.25 / 2)) < 1e-6);
    assert.deepEqual([reports[0].playing, reports[0].t], [true, 2]);
    for (let i = 0; i < 6; i++) meter.measure(quantum(0), quantum(0), false, 3);
    assert.equal(reports.length, 2);  // the first silent window says the sound stopped, the rest say nothing
    assert.deepEqual([reports[1].mic, reports[1].out, reports[1].playing], [0, 0, false]);
    meter.measure(null, quantum(0.1, 100), true, 4);  // no microphone input: playback alone still reports
    assert.equal(reports.length, 3);
    assert.equal(reports[2].mic, 0);
});

function fixture({ open } = {}) {
    const tracks = [Object.assign(new EventTarget(), { enabled: true, stopped: false, stop() { this.stopped = true; } })];
    const media = { getTracks: () => tracks, getAudioTracks: () => tracks };
    const contexts = [], nodes = [], sockets = [], requests = [], views = [], captions = [], levels = [], settled = [], notices = [];
    const timers = new Map();
    let timerId = 0;
    class AudioContext {
        constructor() { this.sampleRate = 48000; this.destination = {}; this.outputLatency = 0.12; contexts.push(this); }
        get audioWorklet() { return { addModule: async () => {} }; }
        resume() { return Promise.resolve(); }
        close() { this.closed = true; return Promise.resolve(); }
        createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    }
    class AudioWorkletNode {
        constructor() {
            this.messages = [];
            this.port = { postMessage: data => this.messages.push(data), close() {} };
            nodes.push(this);
        }
        connect() {}
        disconnect() { this.disconnected = true; }
    }
    const env = { isSecureContext: true, navigator: { mediaDevices: { getUserMedia: async () => media } },
        AudioContext, AudioWorkletNode, WebSocket: class {}, crypto: { randomUUID: () => 'call-request' },
        setTimeout: (fn, ms) => { timers.set(++timerId, { fn, ms }); return timerId; },
        clearTimeout: id => timers.delete(id) };
    const socket = path => {
        const sock = { path, readyState: 0, bufferedAmount: 0, sent: [],
            send(data) { this.sent.push(typeof data === 'string' ? JSON.parse(data) : decodeFrame(data)); },
            close() { this.readyState = 3; this.closed = true; this.onclose?.({ code: 1000, reason: '' }); },
            connect() { this.readyState = 1; this.onopen(); } };
        sockets.push(sock); return sock;
    };
    const session = new CallSession({ chatId: 71, env, socket, model: () => ({ vision: true }), open: async body => {
        requests.push(body); return open ? open(body) : { call_id: 'c', ws_path: '/ws/call/c', vision: true };
    }, changed: view => views.push(view), caption: msg => captions.push(msg), level: data => levels.push(data),
    settled: view => settled.push(view), notice: words => notices.push(words) });
    // The shared page lease reads the page environment, just as the session does.
    for (const method of ['start', 'applyDevices']) {
        const run = session[method].bind(session);
        session[method] = (...args) => {
            Object.defineProperty(globalThis, 'navigator', { configurable: true, value: env.navigator });
            globalThis.isSecureContext = true;
            return run(...args);
        };
    }
    // Server messages arrive the way the page meets them: through the call socket.
    const state = msg => sockets.at(-1).onmessage({ data: JSON.stringify({ type: 'state', ...msg }) });
    return { session, env, tracks, contexts, nodes, sockets, requests, views, captions, levels, settled, notices, timers, state };
}

test('feature detection names why a surface cannot call, and Telegram hides Talk', () => {
    const { env } = fixture();
    assert.deepEqual(callAvailability(env), { supported: true, code: '' });
    for (const [override, code] of [[{ isSecureContext: false }, 'insecure'], [{ navigator: {} }, 'no_microphone_api'],
        [{ AudioWorkletNode: null }, 'no_live_audio'], [{ WebSocket: null }, 'no_call_socket'],
        // The desktop app's WebView without the microphone: the old app, not "this browser".
        [{ navigator: {}, pywebview: { api: {} } }, 'old_app']]) {
        const result = callAvailability({ ...env, ...override });
        assert.equal(result.supported, false); assert.equal(result.code, code); assert.equal(result.hidden, undefined);
    }
    for (const extra of [{ Telegram: { WebApp: {} } }, { document: { documentElement: { dataset: { ouroborosHost: 'telegram' } } } },
        { parent: { Telegram: { WebApp: {} } } }]) assert.equal(callAvailability({ ...env, ...extra }).hidden, true);
    assert.equal(mediaFailure({ name: 'NotAllowedError' }), 'permission_denied');
    assert.equal(mediaFailure({ name: 'NotFoundError' }), 'no_microphone');
    assert.equal(mediaFailure({ name: 'NotReadableError' }), 'microphone_unreadable');
    assert.equal(mediaFailure(new Error('anything else')), 'call_failed');
});

test('vision comes from the selected catalog model, even if admission disagrees', async () => {
    const f = fixture();
    f.session.model = () => ({ vision: false });
    try {
        await f.session.start();
        assert.equal(f.session.supportsVision, false);
    } finally { f.session.end(); }
});

for (const vision of [true, false]) test(`sharing remains available with native vision=${vision}`, async () => {
    const f = fixture();
    f.session.model = () => ({ vision });
    const requested = [];
    f.session.vision.toggle = kind => { requested.push(kind); };
    try {
        await f.session.start();
        f.sockets[0].connect();
        assert.equal(f.session.supportsVision, vision, 'the engine sense remains truthful');
        assert.equal(f.sockets[0].sent[0].video, true, 'blind engines receive exact retained-frame paths');
        f.session.toggleVision('camera');
        f.session.toggleVision('screen');
        f.session.toggleVision('invented');
        assert.deepEqual(requested, ['camera', 'screen']);
        f.session.end();
        f.session.toggleVision('camera');
        assert.equal(requested.length, 2, 'an ended call cannot begin capture');
    } finally { f.session.end(); }
});

test('a call shows its own phases: permission, admission, then every server phase it reports', async () => {
    const f = fixture();
    try {
        await f.session.start();
        assert.deepEqual(f.views.map(view => view.state), ['permission', 'admission']);
        assert.deepEqual(f.requests, [{ chat_id: 71, client_message_id: 'call-request' }]);  // no per-call fields
        const socket = f.sockets[0]; socket.connect();
        assert.deepEqual(socket.sent[0], { type: 'hello', protocol: 1, role: 'owner', mic: true, speaker: true,
            video: true, rate: 48000, label: 'Owner' });
        f.state({ state: 'preparing', reason: '', phase: 'memory', engine: 'google', detail: '', action: '' });
        assert.deepEqual([f.session.state, f.views.at(-1).phase], ['preparing', 'memory']);
        assert.equal(f.tracks[0].enabled, false);  // nothing leaves the microphone before the call is live
        f.state({ state: 'connecting', reason: '', phase: '', engine: 'google' });
        assert.deepEqual([f.session.state, f.views.at(-1).phase], ['connecting', '']);
        f.state({ state: 'live' });
        assert.equal(f.session.state, 'live');
        assert.ok(f.views.at(-1).liveSince > 0);
        assert.equal(f.tracks[0].enabled, true);
        // An old server sends only state and reason.
        f.state({ state: 'reconnecting', reason: 'session_cap' });
        assert.deepEqual([f.views.at(-1).state, f.views.at(-1).code], ['reconnecting', 'session_cap']);
        f.state({ state: 'live' });
        assert.equal(f.views.at(-1).code, '');
        f.session.receive(JSON.stringify({ type: 'activity', activity: 'working', label: 'Searching the web' }));
        assert.deepEqual(f.views.at(-1).activity, { working: true, label: 'Searching the web' });
        f.session.receive(JSON.stringify({ type: 'activity', activity: 'idle', label: '' }));
        assert.deepEqual(f.views.at(-1).activity, { working: false, label: '' });
        // A newer server's phase or message changes nothing here; the call goes on.
        f.state({ state: 'warming_up' });
        f.session.receive(JSON.stringify({ type: 'something_new', value: 1 }));
        assert.equal(f.session.state, 'live');
        f.state({ state: 'closed', reason: 'provider_closed', detail: 'Session ended by the provider', engine: 'google', action: 'retry' });
        assert.deepEqual([f.session.state, f.session.code, f.session.detail, f.session.action],
            ['closed', 'provider_closed', 'Session ended by the provider', 'retry']);
        assert.equal(f.settled.length, 1);
        assert.equal(f.tracks[0].stopped, true); assert.equal(f.contexts[0].closed, true);
        assert.equal(socket.closed, true); assert.equal(f.nodes[0].disconnected, true);
        assert.equal(f.session.active, false);
    } finally { f.session.stop(); }
});

test('a caption longer than a peer control, counted in UTF-8 bytes, keeps the call and its whole words', async () => {
    const f = fixture();
    const words = 'Синтетическая длинная реплика звонка 🐍. '.repeat(300);
    assert.ok(words.length < 16 * 1024 && new TextEncoder().encode(words).length > 16 * 1024);
    try {
        await f.session.start();
        const socket = f.sockets[0]; socket.connect();
        f.state({ state: 'live' });
        const message = data => socket.onmessage({ data: JSON.stringify(data) });
        message({ type: 'caption', speaker: 'owner', text: words, final: true, item_id: 'owner-1', replace: false });
        message({ type: 'caption', speaker: 'ouroboros', text: words, final: false, item_id: 'answer-1' });
        message({ type: 'caption', speaker: 'ouroboros', text: words, final: true, item_id: 'answer-1', replace: true });
        assert.equal(f.session.state, 'live');
        assert.deepEqual(f.captions.map(({ speaker, text, final }) => [speaker, text, final]),
            [['owner', words, true], ['ouroboros', words, false], ['ouroboros', words, true]]);
        // The same call goes on: a small message reads, the owner still mutes and the audio keeps its item.
        message({ type: 'flush', epoch: 1 });
        assert.equal(f.session.epoch, 1);
        f.session.setMuted(true);
        assert.deepEqual(socket.sent.at(-1), { type: 'mute', muted: true });
        // Only the message's size stopped being a refusal.
        socket.onmessage({ data: 42 });
        assert.deepEqual([f.session.state, f.session.code], ['failed', 'protocol_mismatch']);
    } finally { f.session.stop(); }
    const broken = fixture();
    try {
        await broken.session.start();
        broken.sockets[0].connect();
        broken.state({ state: 'live' });
        broken.sockets[0].onmessage({ data: `{"type":"caption","text":"${words}` });
        assert.deepEqual([broken.session.state, broken.session.code], ['failed', 'protocol_mismatch']);
    } finally { broken.session.stop(); }
});

test('only a socket that never answers is bounded; a phase that reports itself has no clock', async () => {
    const silent = fixture();
    try {
        await silent.session.start();
        silent.sockets[0].connect();
        const [[, bound]] = [...silent.timers];
        assert.equal(bound.ms, 15000);
        bound.fn();  // no message at all
        assert.deepEqual([silent.session.state, silent.session.code], ['failed', 'socket_silent']);
        assert.equal(silent.settled.length, 1);
    } finally { silent.session.stop(); }
    const slow = fixture();
    try {
        await slow.session.start();
        slow.sockets[0].connect();
        assert.equal(slow.timers.size, 1);
        slow.state({ state: 'preparing', reason: '', phase: 'memory' });
        assert.equal(slow.timers.size, 0);  // any message ends the transport bound; preparing may take its time
        assert.equal(slow.session.state, 'preparing');
    } finally { slow.session.stop(); }
});

test('an unexplained close ends visibly with its own words, not "finished" and not a retry loop', async () => {
    const f = fixture();
    try {
        await f.session.start();
        f.sockets[0].connect();
        f.state({ state: 'live' });
        f.sockets[0].onclose({ code: 1011, reason: '' });
        assert.deepEqual([f.session.state, f.session.code, f.session.detail], ['failed', 'socket_closed', '']);
        assert.equal(f.requests.length, 1);  // nothing reopened on its own
    } finally { f.session.stop(); }
    const g = fixture();
    try {
        await g.session.start();
        g.sockets[0].connect();
        g.sockets[0].onclose({ code: 1008, reason: 'Policy violation' });
        assert.deepEqual([g.session.code, g.session.detail], ['socket_closed', 'Policy violation']);
    } finally { g.session.stop(); }
});

test('a socket the door closed on a call that already ended ends calmly, pointing to the room', async () => {
    const f = fixture();
    try {
        await f.session.start();
        f.sockets[0].connect();
        f.state({ state: 'live', detail: 'An earlier phase' });
        // A frame met the ended call, so the door closed the socket (`call_closed`) and the queued ending never came.
        f.sockets[0].onclose({ code: 1008, reason: 'call_closed' });
        assert.deepEqual([f.session.state, f.session.code, f.session.detail, f.session.action],
            ['closed', 'call_closed', '', '']);
        assert.equal(f.requests.length, 1);  // nothing reopened on its own
    } finally { f.session.stop(); }
});

test('a joining tab uses only a room ending heard before its socket failed, on either side of POST and connection', async () => {
    const ended = { chat_id: 71, call_id: 'c' };
    for (const when of ['during POST', 'connecting', 'before first frame', 'other call', 'other room', 'attached']) {
        const f = fixture({ open: () => {
            if (when === 'during POST') f.session.roomFinished(ended);
            return { call_id: 'c', ws_path: '/ws/call/c', joined: true };
        } });
        try {
            await f.session.start();
            const socket = f.sockets[0];
            if (when === 'during POST') assert.equal(socket, undefined);
            if (when === 'connecting') f.session.roomFinished(ended);
            if (when === 'before first frame') { socket.connect(); f.session.roomFinished(ended); }
            if (when === 'attached') { socket.connect(); f.state({ state: 'live' }); }
            if (when === 'other call') f.session.roomFinished({ ...ended, call_id: 'other' });
            if (when === 'other room') f.session.roomFinished({ ...ended, chat_id: 72 });
            socket?.onerror?.();
            if (when === 'attached') {
                assert.equal(f.session.code, 'socket_closed');
                f.session.roomFinished(ended);
            }
            const known = ['during POST', 'connecting', 'before first frame'].includes(when);
            assert.deepEqual([f.session.state, f.session.code], known ? ['closed', 'call_closed'] : ['failed', 'socket_closed'], when);
            // A call known to be over closes in calm words with no Try again; a failure keeps its own words and step.
            const shown = callPresentation(f.session.view());
            assert.deepEqual(known ? [shown.title, shown.actions.length] : [shown.tone, shown.actions.map(a => a.kind)],
                known ? ['The call ended; the room has the details', 0] : ['error', ['retry']], when);
            assert.equal(f.settled.length, 1, when);
            assert.equal(f.requests.length, 1, when);
        } finally { f.session.stop(); }
    }
});

test('a tab whose own socket failed first keeps that failure when the call is later heard to have ended', async () => {
    // The ending, heard only afterwards, does not say whether it caused the failure: nothing is rewritten after the fact.
    const failures = {
        'socket error': [socket => socket.onerror(), 'socket_closed', ''],
        'close without words': [socket => socket.onclose({ code: 1006, reason: '' }), 'socket_closed', ''],
        'close with words': [socket => socket.onclose({ code: 1008, reason: 'Policy violation' }), 'socket_closed', 'Policy violation'],
        'no answer': [(socket, f) => [...f.timers.values()][0].fn(), 'socket_silent', ''],
    };
    for (const [name, [fail, code, detail]] of Object.entries(failures)) {
        const f = fixture({ open: () => ({ call_id: 'c', ws_path: '/ws/call/c', joined: true }) });
        try {
            await f.session.start();
            assert.equal(f.sockets[0].readyState, 0, name);  // its own socket never connected
            fail(f.sockets[0], f);
            const shown = callPresentation(f.session.view());
            assert.deepEqual([f.session.state, f.session.code, f.session.detail, shown.actions.map(a => a.kind)],
                ['failed', code, detail, ['retry']], name);
            f.session.roomFinished({ chat_id: 71, call_id: 'c' });  // the first tab's End, heard after the failure
            assert.deepEqual([f.session.state, f.session.code, f.session.detail], ['failed', code, detail], name);
            assert.deepEqual(callPresentation(f.session.view()), shown, name);
            assert.equal(f.settled.length, 1, name);
            assert.equal(f.requests.length, 1, name);  // nothing reopened on its own
        } finally { f.session.stop(); }
    }
});

test('a silent joined socket keeps Retry when its own error bye ends the call', async () => {
    const f = fixture({ open: () => ({ call_id: 'c', ws_path: '/ws/call/c', joined: true }) });
    try {
        await f.session.start();
        const socket = f.sockets[0];
        socket.connect();
        const [bound] = f.timers.values();
        bound.fn();
        assert.deepEqual(socket.sent.at(-1), { type: 'bye', reason: 'client_error' });
        f.session.roomFinished({ chat_id: 71, call_id: 'c' });
        assert.deepEqual([f.session.state, f.session.code], ['failed', 'socket_silent']);
        assert.equal(f.settled.length, 1);
    } finally { f.session.stop(); }
});

test('a later ending preserves a fresh call failure and a joined socket lost after open', async () => {
    for (const joined of [false, true]) {
        const f = joined ? fixture({ open: () => ({ call_id: 'c', ws_path: '/ws/call/c', joined }) }) : fixture();
        try {
            await f.session.start();
            const socket = f.sockets[0];
            if (joined) socket.connect();  // no first frame
            socket.readyState = 3;
            socket.onclose({ code: 1006, reason: '' });
            f.session.roomFinished({ chat_id: 71, call_id: 'c' });
            assert.deepEqual([f.session.state, f.session.code], ['failed', 'socket_closed']);
            assert.equal(f.settled.length, 1);
        } finally { f.session.stop(); }
    }
});

test('admission refusals keep the server code and words; a call uses the engine selected in feature Settings', async () => {
    const refused = fixture({ open: () => { const error = new Error('No live model is set'); error.status = 400;
        error.body = { ok: false, code: 'call_model_missing', error: 'No live model is set for this engine in Settings (Models, Live calls).' };
        throw error; } });
    try {
        await refused.session.start();
        assert.deepEqual([refused.session.state, refused.session.code], ['failed', 'call_model_missing']);
        assert.match(refused.session.words, /No live model is set for this engine/);
        assert.equal(refused.tracks[0].stopped, true);
    } finally { refused.session.stop(); }
    const plain = fixture();
    try {
        await plain.session.start({ engine: 'a-removed-engine' });  // a stale caller cannot choose an engine
        assert.deepEqual(Object.keys(plain.requests[0]).sort(), ['chat_id', 'client_message_id']);
    } finally { plain.session.stop(); }
});

test('mic frames, mute, levels with output latency, and the owner End', async () => {
    const f = fixture();
    try {
        await f.session.start();
        const socket = f.sockets[0]; socket.connect();
        f.state({ state: 'live' });
        const audio = () => ({ type: 'capture', generation: f.session.captureGeneration, rate: 48000, pcm: new Int16Array([100]) });
        f.session.onAudio(audio());
        assert.equal(socket.sent.at(-1).rate, 48000); assert.equal(socket.sent.at(-1).kind, 1);
        const old = audio();
        f.session.setMuted(true);
        assert.equal(f.tracks[0].enabled, false);
        assert.deepEqual(socket.sent.at(-1), { type: 'mute', muted: true });
        const sent = socket.sent.length; f.session.onAudio(audio());
        assert.equal(socket.sent.length, sent);
        // Muted, the light still hears Ouroboros: levels keep coming, delayed by the output latency.
        f.session.onAudio({ type: 'level', mic: 0, out: 10 ** (-30 / 20), playing: true, t: 1 });
        assert.equal(f.levels.length, 1);
        assert.equal(f.levels[0].mic, 0);
        assert.ok(f.levels[0].out > 0.6);
        assert.deepEqual([f.levels[0].playing, f.levels[0].latency], [true, 0.12]);
        f.session.setMuted(false); f.session.onAudio(old);
        assert.equal(socket.sent.at(-1).type, 'mute');  // a capture from before the toggle is never sent
        f.session.end();
        assert.deepEqual([f.session.state, f.session.code], ['ended', 'owner_end']);
        assert.deepEqual(socket.sent.at(-1), { type: 'bye', reason: 'left' });
        assert.equal(f.settled.length, 1);
        f.session.dismiss();
        assert.equal(f.session.state, 'idle');
    } finally { f.session.stop(); }
});

test('a device change during a call replaces the microphone in place and keeps mute; a failed change keeps the call', async () => {
    const f = fixture();
    const next = [Object.assign(new EventTarget(), { enabled: true, stop() { this.stopped = true; } })];
    try {
        await f.session.start();
        f.sockets[0].connect();
        f.state({ state: 'live' });
        f.session.setMuted(true);
        const asked = [];
        f.env.navigator.mediaDevices.getUserMedia = async (constraints) => {
            asked.push(constraints);
            return { getTracks: () => next, getAudioTracks: () => next };
        };
        await f.session.applyDevices({ ...DEFAULT_DEVICE_PREFS, mic: 'usb-mic' });
        assert.equal(asked[0].audio.deviceId.exact, 'usb-mic');
        assert.equal(f.tracks[0].stopped, true);  // the old microphone is released
        assert.equal(next[0].enabled, false);     // the new one is muted, as the call is
        assert.equal(f.session.state, 'live');
        // The same choice again reopens nothing; a speaker or camera choice is not a microphone change.
        await f.session.applyDevices({ ...DEFAULT_DEVICE_PREFS, mic: 'usb-mic', speaker: 'headphones' });
        assert.equal(asked.length, 1);
        f.env.navigator.mediaDevices.getUserMedia = async () => { throw { name: 'NotReadableError' }; };
        await f.session.applyDevices({ ...DEFAULT_DEVICE_PREFS, mic: 'other' });
        assert.equal(f.session.state, 'live');
        assert.equal(next[0].stopped, undefined);  // the working microphone stays
        assert.match(f.notices.at(-1), /could not change/);
    } finally { f.session.stop(); }
});

test('a chosen microphone that is gone opens the system one, and the owner is told', async () => {
    const f = fixture();
    const store = new Map([['ouroboros.call.devices', JSON.stringify({ mic: 'unplugged' })]]);
    f.env.localStorage = { getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value) };
    const asked = [];
    const open = f.env.navigator.mediaDevices.getUserMedia;
    f.env.navigator.mediaDevices.getUserMedia = async (constraints) => {
        asked.push(constraints);
        if (constraints.audio.deviceId) throw { name: 'OverconstrainedError' };
        return open(constraints);
    };
    try {
        await f.session.start();
        assert.equal(asked.length, 2);
        assert.equal(asked[1].audio.deviceId, undefined);
        assert.match(f.notices[0], /chosen microphone is not connected/);
        assert.equal(f.session.state, 'admission');
    } finally { f.session.stop(); }
});

test('item binding, final captions, playback acknowledgements and stale epochs never claim queued audio', async () => {
    const f = fixture();
    try {
        await f.session.start(); f.sockets[0].connect();
        const caption = (item_id, extra = {}) => f.session.receive(JSON.stringify({ type: 'caption', speaker: 'ouroboros', item_id, text: '<b>literal</b>', final: false, ...extra }));
        const audio = epoch => encodeFrame({ kind: 2, epoch, rate: 48000, pcm: new Int16Array([100]) });
        let arrived = 0;
        f.session.arrived = () => { arrived += 1; };
        assert.throws(() => f.session.receive(audio(0)), /without its speech item/);
        caption('one'); f.session.receive(audio(0));
        assert.equal(f.nodes[0].messages.at(-1).item_id, 'one');
        assert.equal(f.sockets[0].sent.filter(m => m.type === 'played').length, 0);
        caption('two'); caption('one', { final: true }); f.session.receive(audio(0));
        assert.equal(f.nodes[0].messages.at(-1).item_id, 'two');
        f.session.onAudio({ type: 'played', item_id: 'one', played_ms: 17 });
        f.session.onAudio({ type: 'played', item_id: 'one', played_ms: 10 });
        assert.deepEqual(f.sockets[0].sent.at(-1), { type: 'played', item_id: 'one', played_ms: 17 });
        f.session.receive(JSON.stringify({ type: 'flush', epoch: 1 }));
        const count = f.nodes[0].messages.length;
        f.session.receive(audio(0));
        assert.equal(f.nodes[0].messages.length, count);
        caption('three', { epoch: 1 });
        f.session.receive(JSON.stringify({ type: 'flush', epoch: 0 }));
        f.session.receive(audio(1));
        assert.equal(f.nodes[0].messages.at(-1).item_id, 'three');
        assert.equal(arrived, 3);  // the light hears of every frame that will play, and of no other
        assert.equal(f.captions[0].text, '<b>literal</b>');
        assert.equal(f.captions[0].call_id, 'c');  // captions carry their call for reconciliation
    } finally { f.session.stop(); }
});

test('a level from before the flush keeps its microphone and loses the playback that was cut', async () => {
    const f = fixture();
    let flushes = 0;
    f.session.flushed = () => { flushes += 1; };
    try {
        await f.session.start(); f.sockets[0].connect();
        const level = (epoch) => {
            f.session.onAudio({ type: 'level', mic: 0.1, out: 0.1, playing: true, epoch });
            const { mic, out, playing } = f.levels.at(-1);
            return [mic > 0, out > 0, playing];
        };
        const flush = epoch => f.session.receive(JSON.stringify({ type: 'flush', epoch }));
        assert.deepEqual(level(0), [true, true, true]);
        flush(1);
        assert.deepEqual(level(0), [true, false, false]);
        assert.deepEqual(level(1), [true, true, true]);
        flush(1); flush(0);  // the same epoch, an older one: nothing new was cut
        assert.equal(flushes, 1);
        f.session.epoch = 65535;
        flush(0);  // the counter wraps
        assert.equal(flushes, 2);
        assert.deepEqual([level(65535), level(0)], [[true, false, false], [true, true, true]]);
    } finally { f.session.stop(); }
});

test('a page reports its exact rendered samples, and a last sample is news when floored milliseconds are not', async () => {
    // A first whole 1,000 ms item at 24 -> 48 kHz is 47,999 samples: 999 ms, as is one sample short of it.
    const reports = [];
    const buffer = new PlaybackBuffer(48000, data => reports.push(data));
    buffer.push({ item_id: 'said', epoch: 0, rate: 48000, pcm: new Int16Array(47999) });
    for (let i = 0; i < 400; i++) buffer.render(new Float32Array(128));
    assert.deepEqual(reports.at(-1), { type: 'played', item_id: 'said', played_ms: 999, played_samples: 47999 });
    const f = fixture();
    try {
        await f.session.start(); f.sockets[0].connect();
        const played = () => f.sockets[0].sent.filter(m => m.type === 'played');
        f.session.onAudio({ type: 'played', item_id: 'said', played_ms: 999, played_samples: 47998 });
        f.session.onAudio({ type: 'played', item_id: 'said', played_ms: 999, played_samples: 47999 });
        f.session.onAudio({ type: 'played', item_id: 'said', played_ms: 999, played_samples: 47999 });
        assert.deepEqual(played(), [{ type: 'played', item_id: 'said', played_ms: 999, played_samples: 47998 },
            { type: 'played', item_id: 'said', played_ms: 999, played_samples: 47999 }]);
    } finally { f.session.stop(); }
});

test('a screen frame queued in the call socket is not a slow audio uplink', async () => {
    const f = fixture();
    try {
        await f.session.start(); f.sockets[0].connect();
        f.state({ state: 'live' });
        const capture = () => f.session.onAudio({ type: 'capture', generation: f.session.captureGeneration, rate: 24000, pcm: new Int16Array(480) });
        // A 300 KiB JPEG just went into the socket (owner's screen share, 27.10): audio is not behind.
        f.session.vision.pendingBytes = 300 * 1024;
        f.sockets[0].bufferedAmount = 300 * 1024 + 960;
        capture();
        assert.equal(f.session.state, 'live');
        // The frame drains; the pending bound follows the socket down and never grows back on its own.
        f.sockets[0].bufferedAmount = 960; capture();
        assert.equal(f.session.vision.pendingBytes, 960);
        f.sockets[0].bufferedAmount = 0; capture();
        assert.equal(f.session.vision.pendingBytes, 0);
        // Real audio backlog with no frame in flight still ends the call as before.
        f.sockets[0].bufferedAmount = 24000 * 2 + 1; capture();
        assert.equal(f.session.code, 'slow_uplink');
    } finally { f.session.stop(); }
});

test('a slow upload\'s reduced or paused picture is kept until the server says it is whole or the call ends, not when the page stops sharing', async () => {
    const f = fixture();
    const video = (status, kind) => f.session.receive(JSON.stringify({ type: 'video', status, kind }));
    try {
        await f.session.start(); f.sockets[0].connect();
        f.state({ state: 'live' });
        assert.equal(f.views.at(-1).video, null);
        video('reduced', 'screen');
        assert.deepEqual(f.views.at(-1).video, { status: 'reduced', kind: 'screen' });
        video('paused', '');
        assert.deepEqual(f.views.at(-1).video, { status: 'paused', kind: '' });
        video('ok', 'screen');
        assert.equal(f.views.at(-1).video, null);
        // A status this page does not know belongs to a newer server: it changes nothing.
        video('paused', 'camera'); const seen = f.views.length;
        video('blurred', 'camera');
        assert.equal(f.views.length, seen);
        assert.deepEqual(f.session.view().video, { status: 'paused', kind: 'camera' });
        // The share stopped: the server owns the notice (another peer's share may still be reduced), so the page
        // keeps it until the server's own word.
        f.session.vision.stop();
        assert.deepEqual(f.session.view().video, { status: 'paused', kind: 'camera' });
        video('ok', 'camera');
        assert.equal(f.views.at(-1).video, null);
        video('reduced', 'camera');
        f.state({ state: 'closed', reason: 'finished' });
        assert.equal(f.views.at(-1).video, null);
        assert.equal(f.session.state, 'closed');
    } finally { f.session.stop(); }
});

test('permission and transport failures release everything; the microphone has one owner, then the next', async () => {
    const f = fixture(), other = fixture();
    try {
        await f.session.start();
        await other.session.start();
        assert.deepEqual([other.session.state, other.session.code], ['failed', 'microphone_busy']);
        assert.equal(other.requests.length, 0);
        f.sockets[0].onerror(); assert.equal(f.session.state, 'failed');
        await other.session.start(); other.sockets[0].connect();
        other.state({ state: 'live' });
        other.sockets[0].bufferedAmount = 48000 * 2 + 1;
        other.session.onAudio({ type: 'capture', generation: other.session.captureGeneration, rate: 48000, pcm: new Int16Array([1]) });
        assert.equal(other.session.code, 'slow_uplink'); assert.equal(other.tracks[0].stopped, true);
    } finally { f.session.stop(); other.session.stop(); }
    const denied = fixture();
    denied.env.navigator.mediaDevices.getUserMedia = async () => { throw { name: 'NotAllowedError' }; };
    try {
        await denied.session.start();
        assert.deepEqual([denied.session.state, denied.session.code], ['failed', 'permission_denied']);
        assert.equal(denied.contexts[0].closed, true);
        assert.equal(denied.requests.length, 0);
    } finally { denied.session.stop(); }
});

test('ending while permission or admission is pending cleans up late success and opens nothing paid', async () => {
    let resolveMedia, resolveOpen;
    const f = fixture();
    f.env.navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { resolveMedia = resolve; });
    try {
        const pending = f.session.start();
        assert.equal(f.session.state, 'permission');
        f.session.end();
        assert.equal(f.session.state, 'ended');
        resolveMedia({ getTracks: () => f.tracks }); await pending;
        assert.equal(f.tracks[0].stopped, true); assert.equal(f.requests.length, 0);
    } finally { f.session.stop(); }
    const g = fixture({ open: () => new Promise(resolve => { resolveOpen = resolve; }) });
    try {
        const admission = g.session.start();
        while (!resolveOpen) await new Promise(resolve => setImmediate(resolve));
        assert.equal(g.session.state, 'admission');
        g.session.end(); resolveOpen({ call_id: 'late', ws_path: '/ws/call/late' }); await admission;
        g.sockets[0].connect();
        assert.equal(g.sockets[0].sent[0].mic, false);
        assert.deepEqual(g.sockets[0].sent[1], { type: 'bye', reason: 'left' });
        assert.equal(g.sockets[0].closed, true);
    } finally { g.session.stop(); }
});

for (const outcome of ['success', 'refusal']) {
    test(`an old microphone ${outcome} cannot close the next call`, async () => {
        const f = fixture();
        let resolveOld, rejectOld;
        const open = f.env.navigator.mediaDevices.getUserMedia;
        f.env.navigator.mediaDevices.getUserMedia = () => new Promise((resolve, reject) => {
            resolveOld = resolve; rejectOld = reject;
        });
        const oldTracks = [{ stop() { this.stopped = true; } }];
        try {
            const old = f.session.start();
            while (!rejectOld) await new Promise(resolve => setImmediate(resolve));
            f.session.end();
            f.env.navigator.mediaDevices.getUserMedia = open;
            await f.session.start();
            f.sockets[0].connect(); f.state({ state: 'live' });
            if (outcome === 'refusal') rejectOld({ name: 'NotAllowedError' });
            else resolveOld({ getTracks: () => oldTracks });
            await old;
            assert.equal(f.session.state, 'live');
            assert.equal(f.session.code, '');
            assert.equal(f.sockets[0].closed, undefined);
            assert.equal(f.tracks[0].stopped, false);
            assert.equal(f.requests.length, 1);
            if (outcome === 'success') assert.equal(oldTracks[0].stopped, true);
        } finally { f.session.stop(); }
    });
}

test('gateway client uses the call contract and refuses cross-origin or arbitrary sockets', async () => {
    const old = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
        assert.equal(url, '/api/call/open'); assert.equal(init.method, 'POST');
        assert.deepEqual(JSON.parse(init.body), { chat_id: 9, client_message_id: 'one' });
        return { ok: true, json: async () => ({ call_id: 'one', ws_path: '/ws/call/one' }) };
    };
    try { assert.equal((await openLiveConversation({ chat_id: 9, client_message_id: 'one' })).call_id, 'one'); }
    finally { globalThis.fetch = old; }
    const oldWindow = globalThis.window, oldSocket = globalThis.WebSocket;
    globalThis.window = { location: { href: 'https://app.test/' } };
    globalThis.WebSocket = class { constructor(url) { this.url = url; } };
    try {
        assert.equal(liveConversationSocket('/ws/call/abc').url, 'wss://app.test/ws/call/abc');
        for (const path of ['https://other.test/ws/call/abc', '/ws', '/ws/call/abc?token=test-credential', '//other.test/ws/call/abc'])
            assert.throws(() => liveConversationSocket(path), /Invalid call address/);
    } finally { globalThis.window = oldWindow; globalThis.WebSocket = oldSocket; }
});

test('the registered AudioWorklet captures at device rate, never echoes, and meters while muted', async () => {
    const saved = Object.fromEntries(['AudioWorkletProcessor', 'registerProcessor', 'sampleRate', 'currentTime']
        .map(key => [key, globalThis[key]]));
    let Processor;
    globalThis.sampleRate = 48000;
    globalThis.currentTime = 3.5;
    globalThis.AudioWorkletProcessor = class {
        // A real port detaches what it transfers; so does this one.
        constructor() { this.sent = []; this.port = { postMessage: (msg, transfer) => this.sent.push(transfer ? structuredClone(msg, { transfer }) : msg) }; }
    };
    globalThis.registerProcessor = (name, cls) => { assert.equal(name, 'ouroboros-call-audio'); Processor = cls; };
    try {
        await import('../../skills/live_conversation/ui/call_worklet.js?processor-test');
        const processor = new Processor();
        const kinds = () => processor.sent.map(msg => msg.type);
        processor.port.onmessage({ data: { type: 'capture', enabled: true, generation: 7 } });
        const output = new Float32Array(128);
        for (let i = 0; i < 16; i++) processor.process([[new Float32Array(128).fill(0.5)]], [[output]]);
        assert.deepEqual([...output], Array(128).fill(0));
        // Every window is posted, not only the first: a transferred buffer is replaced by a whole new one.
        const posted = processor.sent.filter(msg => msg.type === 'capture');
        assert.equal(posted.length, 2);
        assert.deepEqual(posted.map(msg => msg.pcm.length), [960, 960]);
        const captured = processor.sent.find(msg => msg.type === 'capture');
        assert.equal(captured.pcm.length, 960); assert.equal(captured.rate, 48000);
        assert.equal(captured.generation, 7); assert.equal(captured.pcm[0], 16384);
        const level = processor.sent.find(msg => msg.type === 'level');
        assert.ok(Math.abs(level.mic - 0.5) < 1e-6);
        assert.deepEqual([level.out, level.playing, level.t], [0, false, 3.5]);
        // Muted (capture off): nothing is captured, the meter still reports what plays.
        processor.port.onmessage({ data: { type: 'capture', enabled: false, generation: 8 } });
        const captures = kinds().filter(kind => kind === 'capture').length;
        processor.port.onmessage({ data: { type: 'audio', epoch: 1, rate: 48000,
            item_id: 'spoken', pcm: new Int16Array(4800).fill(16384) } });
        for (let i = 0; i < 16; i++) processor.process([[new Float32Array(128)]], [[output]]);
        assert.equal(kinds().filter(kind => kind === 'capture').length, captures);
        const playing = processor.sent.filter(msg => msg.type === 'level').at(-1);
        assert.equal(playing.mic, 0);
        assert.ok(playing.out > 0.4 && playing.playing, JSON.stringify(playing));
        assert.deepEqual([level.epoch, playing.epoch], [0, 1]);  // each level names the playback epoch it was measured in
        assert.equal(output[0], 0.5);
        processor.port.onmessage({ data: { type: 'flush', epoch: 2 } });
        assert.equal(processor.sent.at(-1).type, 'played');
        processor.process([[]], [[output]]); assert.equal(output[0], 0);
        // A window that spans a flush keeps its microphone and its pace, and forgets the sound that was cut.
        const levels = () => processor.sent.filter(msg => msg.type === 'level');
        const blocks = count => { for (let i = 0; i < count; i++) processor.process([[new Float32Array(128).fill(0.5)]], [[output]]); };
        while (processor.meter.count) blocks(1);
        const before = levels().length;
        processor.port.onmessage({ data: { type: 'audio', epoch: 2, rate: 48000, item_id: 'next', pcm: new Int16Array(4800).fill(16384) } });
        blocks(4);
        assert.equal(output[0], 0.5);
        processor.port.onmessage({ data: { type: 'flush', epoch: 3 } });
        blocks(4);
        assert.equal(levels().length, before + 1);
        const { epoch, mic, out, playing: sounds } = levels().at(-1);
        assert.deepEqual([epoch, mic, out, sounds], [3, 0.5, 0, false]);
    } finally {
        for (const [key, value] of Object.entries(saved)) {
            if (value === undefined) delete globalThis[key]; else globalThis[key] = value;
        }
    }
});
