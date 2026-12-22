import './fixtures/earlier_core_modules.js';
// The call page on the host web assets of an earlier core (a restart can bring this skill's revision while the app's
// assets are still the old ones): every module of it links, and what the new host adds is read only when it is there.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { acquire } from '../modules/media_capture.js';

const GONE = JSON.parse(readFileSync(new URL('./fixtures/model_unavailable_refusal.json', import.meta.url), 'utf8')).talk.body;
const UI = new URL('../../skills/live_conversation/ui/', import.meta.url);

test('the earlier core really lacks what the new one added', async () => {
    const notices = await import('./fixtures/earlier_core/host_notice_text.js');
    const capture = await import('./fixtures/earlier_core/media_capture.js');
    assert.equal(notices.callModelRefusal, undefined);
    assert.equal(notices.callAdmissionRefusal, undefined);
    assert.equal(capture.captureReasonWords, undefined);
    assert.equal(typeof notices.noticeWords, 'function');
    assert.equal(typeof capture.captureReason, 'function');
});

test('every module of the call page links against it', async () => {
    const { callPresentation } = await import('../../skills/live_conversation/ui/call_capsule.js');
    for (const name of readdirSync(UI).filter(file => file.endsWith('.js'))) await import(new URL(name, UI).href);
    assert.equal(typeof callPresentation, 'function');
});

/** A session whose admission POST is refused with `body`: just enough page for `start()` to reach the door. */
async function refused(body) {
    const { CallSession } = await import('../../skills/live_conversation/ui/call.js');
    const tracks = [Object.assign(new EventTarget(), { enabled: true, stop() {} })];
    const media = { getTracks: () => tracks, getAudioTracks: () => tracks };
    class AudioContext {
        constructor() { this.sampleRate = 48000; this.destination = {}; }
        get audioWorklet() { return { addModule: async () => {} }; }
        resume() { return Promise.resolve(); }
        close() { return Promise.resolve(); }
        createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    }
    class AudioWorkletNode {
        constructor() { this.port = { postMessage() {}, close() {} }; }
        connect() {}
        disconnect() {}
    }
    const env = { isSecureContext: true, navigator: { mediaDevices: { getUserMedia: async () => media } },
        AudioContext, AudioWorkletNode, WebSocket: class {}, crypto: { randomUUID: () => 'call-request' },
        setTimeout: () => 0, clearTimeout() {}, clearInterval() {} };
    const open = async () => { throw Object.assign(new Error(body.error), { status: 409, body }); };
    const session = new CallSession({ chatId: 71, env, socket: () => ({}), model: () => ({ vision: false }), open });
    const prior = { navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'),
        secure: Object.getOwnPropertyDescriptor(globalThis, 'isSecureContext') };
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: env.navigator });
    globalThis.isSecureContext = true;
    try { await session.start(); return session.view(); } finally {
        session.stop();
        for (const [name, descriptor] of [['navigator', prior.navigator], ['isSecureContext', prior.secure]]) {
            if (descriptor) Object.defineProperty(globalThis, name, descriptor); else delete globalThis[name];
        }
    }
}

test('a saved model the engine no longer offers keeps the door’s English and its Try again, never looked up as a phrase', async () => {
    const view = await refused(GONE);
    assert.deepEqual([view.state, view.code, view.words, view.endingNotice], ['failed', 'model_unavailable', GONE.error, null]);
    const { callPresentation } = await import('../../skills/live_conversation/ui/call_capsule.js');
    const sheet = callPresentation(view);
    assert.equal(sheet.title, GONE.error);
    assert.deepEqual(sheet.actions.map(action => action.kind), ['retry']);
});

test('the device tests say their refusals with the earlier core’s microphone copy and this page’s camera copy', async () => {
    const { bindDeviceSettings } = await import('../../skills/live_conversation/ui/call_device_settings.js');
    const nodes = new Map();
    const node = selector => {
        if (!nodes.has(selector)) nodes.set(selector, { dataset: {}, textContent: '', replaceChildren() {} });
        return nodes.get(selector);
    };
    const root = Object.assign(new EventTarget(), { querySelector: node, isConnected: true, getClientRects: () => [{}] });
    let failure = { name: 'NotAllowedError' };
    const env = Object.assign(new EventTarget(), { document: Object.assign(new EventTarget(), { createElement: () => ({}), hidden: false }),
        CustomEvent, localStorage: { getItem: () => null, setItem() {} }, AudioContext: class {},
        navigator: { mediaDevices: { getUserMedia: async () => { throw failure; }, enumerateDevices: async () => [] } },
        setTimeout: () => 1, clearTimeout() {}, cancelAnimationFrame() {} });
    const prior = { navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'), secure: globalThis.isSecureContext };
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: env.navigator });
    globalThis.isSecureContext = true;
    const dispose = bindDeviceSettings(root, env);
    const settle = () => new Promise(resolve => setImmediate(resolve));
    const click = async kind => {
        const event = new Event('click');
        Object.defineProperty(event, 'target', { value: { closest: () => ({ dataset: { callTest: kind } }) } });
        root.dispatchEvent(event);
        await settle();
        return node('[data-call-device-status]').textContent;
    };
    let holder;
    try {
        assert.equal(await click('camera'), 'Camera access was denied. Allow it in your browser or system settings.');
        assert.equal(await click('mic'), 'Microphone access was denied. Allow it in your browser or system settings.');
        failure = null;
        env.navigator.mediaDevices.getUserMedia = async () => ({ getTracks: () => [Object.assign(new EventTarget(), { stop() {} })] });
        holder = await acquire({ kind: 'audio', owner: 'live-call', label: 'Live Conversation', keepWhenHidden: true });
        assert.equal(await click('mic'), 'The microphone is in use by Live Conversation.');
    } finally {
        holder?.release?.();
        dispose();
        if (prior.navigator) Object.defineProperty(globalThis, 'navigator', prior.navigator); else delete globalThis.navigator;
        globalThis.isSecureContext = prior.secure;
    }
});
