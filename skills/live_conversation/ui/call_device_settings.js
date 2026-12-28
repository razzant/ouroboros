/** Client-local device choices and short, explicitly started capture/playback tests.
 *
 * Language: the overlay reads the fixed words, a test's outcome among them. The names the browser gives devices are the
 * owner's hardware and are never looked up (their selects are `data-i18n-skip`); the few option words of ours are said
 * here and said again in place on a language change, which moves no choice, device list or running test. */
import { acquire } from '/static/modules/media_capture.js';
import * as captureModule from '/static/modules/media_capture.js';
import { chromeTextSource, fmt, fmtInto, isEnglish, lookupString, tx, withPassiveLookups } from '/static/modules/i18n.js';
import { listDevices, loadDevicePrefs, microphoneConstraints, cameraConstraints, routeSpeaker, saveDevicePrefs, speakerChoice }
    from './call_devices.js';

const DEVICES = [['mic','audioinput','Microphone'],['speaker','audiooutput','Speaker'],['camera','videoinput','Camera']];
const PROCESSING = [['echoCancellation','Echo cancellation'],['noiseSuppression','Noise suppression'],['autoGainControl','Automatic microphone volume']];
// A device the browser leaves unnamed, and a chosen one that is gone: our words for them.
const UNNAMED = { mic: 'Microphone {number}', speaker: 'Speaker {number}', camera: 'Camera {number}' };
const ABSENT = { mic: 'Microphone not connected', speaker: 'Speaker not connected', camera: 'Camera not connected' };
const TESTS = { mic: 'Test microphone', speaker: 'Play a test sound', camera: 'Test camera' };
// Why a camera test could not open it: the page lease's codes (media_capture.js), in the camera's words.
const CAMERA_REASONS = {
    in_use: 'The camera is in use.',
    no_api: 'Camera capture is unavailable in this browser or desktop app.',
    insecure_origin: 'The camera needs a secure connection (https or this computer).',
    denied: 'Camera access was denied. Allow it in your browser or system settings.',
    no_device: 'No camera is available. Connect one and try again.',
    lost: 'The camera disconnected. Connect it and try again.',
};

/** A refused test's words as `{ template, values }`, the holder's label a literal value. The microphone's are the host's
 * (`captureReasonWords`, which an earlier core's web assets lack: its fixed copy stands, a namespace import keeping the
 * module linking); the camera's are this page's, said of the camera. */
function refusalWords(kind, code, label = '') {
    if (kind === 'camera') {
        return code === 'in_use' && label ? { template: 'The camera is in use by {label}.', values: { label } }
            : { template: CAMERA_REASONS[code] || 'Camera capture stopped.', values: {} };
    }
    if (typeof captureModule.captureReasonWords === 'function') return captureModule.captureReasonWords(code, label);
    return code === 'in_use' && label ? { template: 'The microphone is in use by {label}.', values: { label } }
        : { template: captureModule.captureReason(code), values: {} };
}

/** One of our fixed option words as the option that shows it reads it: an entry the memory scopes to that element (an
 * owner's or an import's) answers first, then the plain one (`tx`, which asks for a missing one). */
export function optionWord(template, option) {
    if (!isEnglish()) {
        const { text, found } = lookupString(template, option);
        if (found && text) return text;
    }
    return tx(template) || template;
}

function unnamedWord(template, number, option) {
    if (!isEnglish()) {
        const english = template.replace('{number}', number);
        const { text, found } = lookupString(english, option, undefined, { key: template, n: number });
        if (found && text) return text;
    }
    return fmt(template, {number});
}

/** Whether `event` (`ouro:settings-page-shown`) shows the page `node` stands on. A form kept for Back is outside the
 * document while its page is away, where no word scoped to that page can answer; its return says our words again. */
export function returnedTo(node, event) {
    const page = node.closest?.('[data-settings-page]');
    return Boolean(page && node.isConnected && event.detail?.path === page.dataset.settingsPage);
}

export function devicesHtml() {
    return `<div class="settings-effort-card" data-call-devices>
        <p class="settings-section-copy">On this device: choices stay in this browser or app and apply to a running call immediately.</p>
        <div class="form-grid two">${DEVICES.map(([key,,label]) => `<label class="ui-field form-field"><span>${label}</span>
            <select class="ui-control" aria-label="${label}" data-call-device="${key}" data-i18n-skip></select>
            <small class="settings-inline-note" data-call-device-note="${key}"></small></label>`).join('')}</div>
        ${PROCESSING.map(([key,label]) => `<label class="ui-field ui-field-inline"><input class="ui-checkbox" type="checkbox"
            data-call-processing="${key}"> ${label}</label>`).join('')}
        <meter data-call-meter min="0" max="1" value="0" aria-label="Microphone level" hidden></meter>
        <video data-call-camera-preview autoplay muted playsinline hidden style="max-width:100%;max-height:180px"></video>
        <div class="settings-toolbar">
            <button type="button" class="btn btn-default btn-sm" data-call-test="mic">Test microphone</button>
            <button type="button" class="btn btn-default btn-sm" data-call-test="speaker">Play a test sound</button>
            <button type="button" class="btn btn-default btn-sm" data-call-test="camera">Test camera</button>
        </div><div class="settings-inline-note" data-call-device-status role="status"></div></div>`;
}

export function bindDeviceSettings(root, env = globalThis) {
    const $ = selector => root.querySelector(selector);
    const media = env.navigator?.mediaDevices;
    const status = $('[data-call-device-status]');
    // A place's window folds away with its page still drawn (`data-leaving`): the page was left at the closing press.
    const onScreen = () => !env.document.hidden && root.isConnected && root.getClientRects().length && !root.closest?.('[data-leaving]');
    let disposed = false, generation = 0, capture = null, context = null, frame = 0, timer = 0;
    let refusal = null;
    const paintRefusal = () => fmtInto(status, refusal.template, refusal.values);
    function clearRefusal() {
        if (!refusal) return;
        refusal = null;
        status.textContent = '';
        delete status.dataset.i18nFmt;
    }
    // The options whose words are ours, each with the producer that says them on that option in the current language.
    const said = new Map();
    // Plain words written only when their English changes: the overlay's translation standing in place stays.
    const write = (node, text) => { if (chromeTextSource(node) !== text) node.textContent = text; };
    async function paint() {
        const prefs = loadDevicePrefs(env);
        const devices = await listDevices(env).catch(() => ({audioinput:[],audiooutput:[],videoinput:[]}));
        if (disposed) return;
        said.clear();
        for (const [key,kind] of DEVICES) {
            const select = $(`[data-call-device="${key}"]`);
            const rows = [{id:'',say:option => optionWord('System default', option)}, ...devices[kind].map((row,i) =>
                (row.label ? row : {...row,say:option => unnamedWord(UNNAMED[key], i + 1, option)}))];
            if (prefs[key] && !rows.some(row => row.id === prefs[key])) {
                rows.push({id:prefs[key],say:option => optionWord(ABSENT[key], option)});
            }
            const made = rows.map(row => {
                const option = env.document.createElement('option'); option.value = row.id;
                if (row.say) said.set(option, row.say);
                else option.textContent = row.label;
                return option;
            });
            select.replaceChildren(...made);
            // Ours are said once their option is in the page, where an entry scoped to it can answer.
            for (const option of made) if (said.has(option)) option.textContent = said.get(option)(option);
            select.value = prefs[key];
            select.disabled = key === 'speaker' && !speakerChoice(env);
            write($(`[data-call-device-note="${key}"]`), select.disabled
                ? 'This browser follows the system speaker. Choose it in your system’s sound settings.' : '');
        }
        for (const [key] of PROCESSING) $(`[data-call-processing="${key}"]`).checked = prefs[key];
    }
    // Another language: our option words again, in place. The device names, the choice and a running test stay.
    const language = () => withPassiveLookups(() => {
        for (const [option, say] of said) {
            const text = say(option);
            if (option.textContent !== text) option.textContent = text;
        }
        if (refusal) paintRefusal();
    });
    function stop() {
        generation++;
        env.clearTimeout(timer); env.cancelAnimationFrame?.(frame);
        const lease = capture; capture = null; lease?.release();
        context?.close().catch(() => {}); context = null;
        $('[data-call-meter]').hidden = true;
        const preview = $('[data-call-camera-preview]'); preview.srcObject = null; preview.hidden = true;
        for (const [key] of DEVICES) write($(`[data-call-test="${key}"]`), TESTS[key]);
    }
    async function test(kind) {
        if (disposed || !onScreen()) return;
        if (capture || context) { stop(); return; }
        clearRefusal();
        const token = ++generation, prefs = loadDevicePrefs(env);
        const current = () => !disposed && token === generation;
        try {
            if (kind === 'speaker') {
                const audio = new env.AudioContext(); context = audio;
                await audio.resume();
                if (!current()) return;
                await routeSpeaker(audio, prefs);
                if (!current()) return;
                const oscillator = audio.createOscillator(), gain = audio.createGain();
                oscillator.frequency.value = 660; gain.gain.value = .12;
                oscillator.connect(gain).connect(audio.destination);
                oscillator.start(); oscillator.stop(audio.currentTime + .3);
                timer = env.setTimeout(stop, 500);
                status.textContent = 'If you heard the soft note, the speaker works.';
                return;
            }
            const pending = acquire({kind:kind === 'camera' ? 'camera' : 'audio', owner:root, label:'Call device test',
                constraints:kind === 'camera' ? cameraConstraints(prefs).video : microphoneConstraints(prefs).audio});
            capture = pending.release ? pending : null;
            const lease = await pending;
            if (!current()) { lease.release?.(); return; }
            if (lease.code) {
                capture = null;
                refusal = refusalWords(kind, lease.code, lease.label);
                paintRefusal();
                return;
            }
            capture = lease;
            lease.signal.addEventListener('abort', () => { if (current()) stop(); }, {once:true});
            $(`[data-call-test="${kind}"]`).textContent = 'Stop the test';
            timer = env.setTimeout(stop, 15000);
            if (kind === 'camera') {
                const preview = $('[data-call-camera-preview]'); preview.srcObject = lease.stream; preview.hidden = false;
                await preview.play().catch(() => {});
                if (!current()) return;
                status.textContent = 'This camera preview stays on this device.';
            } else {
                const audio = new env.AudioContext(); context = audio; await audio.resume();
                if (!current()) return;
                const analyser = audio.createAnalyser(); analyser.fftSize = 512;
                audio.createMediaStreamSource(lease.stream).connect(analyser);
                const samples = new Float32Array(analyser.fftSize), meter = $('[data-call-meter]'); meter.hidden = false;
                const draw = () => {
                    if (!current()) return;
                    analyser.getFloatTimeDomainData(samples);
                    meter.value = Math.min(1, Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length) * 6);
                    frame = env.requestAnimationFrame(draw);
                };
                draw(); status.textContent = 'Speak: the meter follows your microphone.';
            }
            void paint();
        } catch {
            if (!current()) return;
            stop(); status.textContent = 'The device test could not start. Check this browser’s device permissions.';
        }
    }
    const changed = event => {
        const {callDevice, callProcessing} = event.target.dataset;
        if (callDevice) saveDevicePrefs({[callDevice]:event.target.value}, env);
        else if (callProcessing) saveDevicePrefs({[callProcessing]:event.target.checked}, env);
        else return;
        stop();
    };
    const clicked = event => { const kind = event.target.closest?.('[data-call-test]')?.dataset.callTest; if (kind) void test(kind); };
    // A section or level can leave while keeping these nodes for Back and leaving autosave bound.
    const left = () => {
        if ((capture || context) && !onScreen()) { stop(); status.textContent = ''; }
    };
    const returned = event => { if (returnedTo(root, event)) language(); };
    root.addEventListener('change', changed); root.addEventListener('click', clicked);
    media?.addEventListener?.('devicechange', paint);
    env.addEventListener?.('ouro:page-shown', left); env.addEventListener?.('pagehide', stop); env.addEventListener?.('ouro:panic', stop);
    env.addEventListener?.('ouro:settings-page-shown', left);
    env.addEventListener?.('ouro:settings-page-shown', returned);
    env.addEventListener?.('ouro:language-changed', language);
    env.document.addEventListener?.('visibilitychange', left);
    void paint();
    return () => {
        disposed = true; stop();
        root.removeEventListener('change', changed); root.removeEventListener('click', clicked);
        media?.removeEventListener?.('devicechange', paint);
        env.removeEventListener?.('ouro:page-shown', left); env.removeEventListener?.('pagehide', stop); env.removeEventListener?.('ouro:panic', stop);
        env.removeEventListener?.('ouro:settings-page-shown', left);
        env.removeEventListener?.('ouro:settings-page-shown', returned);
        env.removeEventListener?.('ouro:language-changed', language);
        env.document.removeEventListener?.('visibilitychange', left);
    };
}
