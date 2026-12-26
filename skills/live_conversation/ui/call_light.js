/** The call's light follows what is heard: the microphone at once, playback when it leaves the
 * speaker (`outputLatency`, else `baseLatency`, later than it was rendered). Two states hold through
 * the gaps of the meter: the owner's voice (`speaking`) and Ouroboros's answer (`heard`), which lasts
 * from its first heard sound until it ends (`turn`) or is cut (`cut`). Colour comes from the
 * call's state (the capsule's `mode` and whose `voice` may show); amplitude comes from here, as two
 * numbers on the composer (`--call-mic`, `--call-out`, 0..1) and one `draw` call per frame for the
 * visual. One frame loop runs only while the room shows a call and something moves: a voice, its
 * fading envelope, or a phase that moves by itself (preparing, listening, thinking). Reduced
 * motion gets calm steps the stylesheet fades and still drawings, never a swell or a travelling light.
 */
import { followLevel } from './call_worklet.js';

// A level this far above the room is somebody's voice; it has stopped below half of it (hysteresis).
const VOICE_GATE = 0.12;
// A call is full duplex, so the owner's voice is a state that holds, not a flicker of the meter: it begins
// once the voice has held a quarter of a second and ends after most of a second below the gate, so a pause
// between words, a clatter or a cough moves the wave without changing the words or the colour.
const OPEN_HOLD_S = 0.25;
const CLOSE_HOLD_S = 0.9;
// One answer has gaps (the queue runs dry), and the microphone may hear the answer itself: a person's voice takes
// the words from an answer only in a longer silence inside it, where a tool may run.
const ANSWER_PAUSE_S = 1;
// The engine's turn can end while the answer's last piece still fills the playback buffer (and is then heard
// `latency` later): the answer lasts this long after its turn, then as long as it is really heard.
const ANSWER_TAIL_S = 0.3;
// The room's own level falls with every quiet moment at once and creeps up this fast (level per second)
// while the room stays loud: a voice keeps dipping between its words, a fan, a street or a far conversation
// does not, so within a few seconds a steady background lifts the gate above itself.
const ROOM_RISE_PER_S = 0.08;
// What reduced motion shows for a voice: a fixed, calm brightness, faded by the stylesheet.
const REDUCED_LEVEL = 0.6;
// Playback levels waiting for their moment: 32 windows of 20 ms outlast any output latency.
const MAX_PENDING = 32;
const MOVING_MODES = new Set(['trace', 'listen', 'think']);

export function createCallLight({ env = globalThis, visible = () => true, heard = () => {}, voice = () => {},
    owner = () => {}, draw = () => {} } = {}) {
    let target = null;
    let active = false;
    let mode = 'still';
    let speaker = '';
    let mic = 0;
    let out = 0;
    let micTarget = 0;
    let outTarget = 0;
    let playing = false;
    let answer = false;     // an answer holds the words
    let answering = false;  // the engine's turn is an answer
    let own = false;        // and a frame of it has come: what is heard before that is still the last answer
    let unfinished = false;  // the held answer is that turn's, so its pauses are its own
    let silentAt = 0;       // when its sound last stopped
    let tailEnds = 0;       // until when it outlasts its turn
    let tail = 0;           // the timer that ends it then: no further message may come
    let delay = 0;          // the last reported output latency (seconds)
    let ownerVoice = false;
    let voicedAt = null;    // when the microphone was last above the gate, an answer sounding or not
    let aboveSince = null;  // when the level last rose over the gate, while it stays there
    let belowSince = null;  // when it last fell under the release, while it stays there
    let release = VOICE_GATE / 2;  // the gate itself for a voice that a cut took on trust, until it holds
    let room = 0;  // the room's own level, under the owner's voice
    let roomAt = null;
    let quiet = 0;  // the hold that still closes the owner's voice after the meter fell silent
    let frame = 0;
    let last = 0;
    const pending = [];
    const now = () => env.performance?.now?.() ?? Date.now();
    const reduced = () => Boolean(env.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);

    function write() {
        target?.style.setProperty('--call-mic', mic.toFixed(3));
        target?.style.setProperty('--call-out', out.toFixed(3));
    }

    function hear(next) {
        if (next && own) unfinished = true;
        if (next === playing) return;
        playing = next;
        if (!playing) { silentAt = now(); settle(); return; }
        if (answer) return;
        // An answer that begins to sound ends the owner's earlier voice; one that goes on opens the gate after it.
        answer = true;
        ownerVoice = false;
        heard(true);
    }

    function settle() {
        env.clearTimeout?.(tail);
        tail = 0;
        if (!answer || playing || unfinished) return;
        const left = tailEnds - now();
        if (left > 0) tail = env.setTimeout?.(settle, left) || 0;
        else { answer = false; heard(false); }
    }

    function due(time) {
        while (pending.length && pending[0].at <= time) {
            const next = pending.shift();
            outTarget = next.out;
            hear(next.playing);
        }
    }

    function schedule() {
        if (!frame && active && visible()) frame = env.requestAnimationFrame(tick);
    }

    function tick(time) {
        frame = 0;
        if (!active || !visible()) {
            // Off screen nothing glows; the light starts from stillness when the room returns.
            mic = out = 0;
            last = 0;
            write();
            return;
        }
        due(time);
        // A woken loop has no previous frame: it takes one frame's time, so the first frame moves.
        const dt = last ? Math.min(0.1, (time - last) / 1000) : 1 / 60;
        last = time;
        const calm = reduced();
        if (calm) {
            mic = micTarget > VOICE_GATE ? REDUCED_LEVEL : 0;
            out = outTarget > VOICE_GATE ? REDUCED_LEVEL : 0;
        } else {
            mic = followLevel(mic, micTarget, dt);
            out = followLevel(out, outTarget, dt);
            if (mic < 0.002) mic = 0;
            if (out < 0.002) out = 0;
        }
        write();
        draw({ mic, out, dt, time: time / 1000, mode, voice: speaker, owner: ownerVoice, reduced: calm });
        const moving = pending.length || (!calm && (mic || out || micTarget || outTarget || MOVING_MODES.has(mode)));
        if (moving) schedule();
        else last = 0;
    }

    function roomLevel(at, heardLevel) {
        // A call starts in a quiet room; the level so far is the room's until this moment joins it.
        const before = room;
        const dt = roomAt === null ? 0 : Math.max(0, at - roomAt) / 1000;
        roomAt = at;
        room = heardLevel <= room ? heardLevel : Math.min(heardLevel, room + ROOM_RISE_PER_S * dt);
        return before;
    }

    function gate(at, voiced) {
        // The words follow the gate (`owner`), never a caption; the gate holds through short gaps either way.
        if (voiced > VOICE_GATE) voicedAt = at;
        const over = voiced > VOICE_GATE && !playing;
        aboveSince = over ? (aboveSince ?? at) : null;
        const holds = over && at - aboveSince >= OPEN_HOLD_S * 1000;
        if (holds) release = VOICE_GATE / 2;
        const under = voiced < release;
        belowSince = under ? (belowSince ?? at) : null;
        if (!ownerVoice && holds && (!answer || at - silentAt >= ANSWER_PAUSE_S * 1000)) {
            answer = unfinished = false;
            ownerVoice = true; voice(); owner(true);
        }
        else if (ownerVoice && under && at - belowSince >= CLOSE_HOLD_S * 1000) { ownerVoice = false; owner(false); }
    }

    // The meter reports the first window of digital silence and then nothing until sound returns
    // (call_worklet.js LevelMeter), so the owner's voice closes itself when its hold runs out.
    function closeInSilence() {
        env.clearTimeout?.(quiet);
        quiet = env.setTimeout?.(() => {
            quiet = 0;
            if (active) gate(now(), 0);
            schedule();  // a loop at rest still shows the owner's colour
        }, Math.max(0, belowSince + CLOSE_HOLD_S * 1000 - now()) + 20) || 0;
    }

    function level({ mic: nextMic = 0, out: nextOut = 0, playing: nextPlaying = false, latency = 0 }) {
        if (!active) return;
        const at = now();
        micTarget = nextMic;
        // The gate reads the voice above the room, so a steady background keeps the words and the colour calm;
        // the wave itself still shows what the microphone hears.
        gate(at, Math.max(0, nextMic - roomLevel(at, nextMic)));
        env.clearTimeout?.(quiet);
        quiet = 0;
        if (!nextMic && !nextOut && !nextPlaying && ownerVoice) closeInSilence();
        delay = latency;
        pending.push({ at: now() + latency * 1000, out: nextOut, playing: nextPlaying });
        if (pending.length > MAX_PENDING) pending.splice(0, pending.length - MAX_PENDING);
        if (visible()) schedule();
        else due(Infinity);  // hidden: no frame would come for it, and no report follows the last one
    }

    /** The engine's turn. A new one that begins while the last answer runs out is another answer, not yet heard. */
    function turn(next) {
        const was = answering;
        answering = active && next === 'answering';
        if (answering || !was) return;
        own = unfinished = false;
        tailEnds = now() + (ANSWER_TAIL_S + delay) * 1000;
        settle();
    }

    /** The server dropped the queued sound. True when that cut an answer, heard or still on its way to the
     * speaker: the words are free at once, and the owner's when this microphone heard a voice just now. It alone can
     * say so: others may be in the call. */
    function cut() {
        const begun = answer || own;
        pending.length = 0;  // rendered, not yet heard: part of what was cut
        outTarget = 0;
        playing = answer = own = unfinished = false;
        if (!begun) return false;
        settle();
        ownerVoice = voicedAt !== null && now() - voicedAt < CLOSE_HOLD_S * 1000;
        if (ownerVoice) { release = VOICE_GATE; belowSince = voicedAt; closeInSilence(); }
        return true;
    }

    function reset() {
        if (frame) env.cancelAnimationFrame?.(frame);
        frame = 0;
        last = 0;
        mic = out = micTarget = outTarget = 0;
        pending.length = 0;
        room = 0;
        roomAt = null;
        env.clearTimeout?.(quiet);
        quiet = 0;
        aboveSince = belowSince = voicedAt = null;
        if (ownerVoice) { ownerVoice = false; owner(false); }
        write();
        const held = answer;
        playing = answer = answering = own = unfinished = false;
        settle();
        if (held) heard(false);
    }

    const wake = () => { if (env.document?.visibilityState !== 'hidden') schedule(); };
    env.document?.addEventListener?.('visibilitychange', wake);
    return {
        attach(element) { target = element; write(); },
        setActive(next) {
            if (next === active) return;
            active = next;
            if (!active) reset();
        },
        /** The capsule's light state and whose voice may show; a change draws the next frame. */
        setMode(nextMode, nextVoice = '') {
            if (nextMode === mode && nextVoice === speaker) return;
            mode = nextMode;
            speaker = nextVoice;
            // A call that ended draws its still state once; a live one draws on its next frame.
            if (!active) draw({ mic: 0, out: 0, dt: 0, time: now() / 1000, mode, voice: speaker, owner: false, reduced: reduced() });
            else schedule();
        },
        level,
        turn,
        /** A frame of the turn's own answer reached the page: an answer still held runs on into it. */
        arrived() { own = answering; unfinished = own && answer; },
        cut,
        wake,
        reset,
        heard: () => answer,
        speaking: () => ownerVoice,
        levels: () => ({ mic, out }),
        destroy() {
            reset();
            active = false;
            target = null;
            env.document?.removeEventListener?.('visibilitychange', wake);
        },
    };
}
