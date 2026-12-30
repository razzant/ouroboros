"""Shared Voice (dictation / TTS) browser fixture helper for Playwright tests."""
from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path
from urllib.parse import urlparse

from tests._subscription_browser_shared import PREVIEW_SCOPE

ROOT = Path(__file__).resolve().parents[1]
TTS_URL = "/api/extensions/device_voice/ui/r1/ui/tts.js"
TRANSCRIBE = "/api/extensions/whisper-voice/transcribe"

FAKES = """(() => {
    const Context = window.AudioContext || window.webkitAudioContext;
    window.__microphones = 0;
    window.__nativeMicrophones = 0;
    // The engine's own capture is never reached here: a call that falls through to it is refused, and counted.
    const capture = window.MediaDevices?.prototype;
    if (capture) Object.defineProperty(capture, 'getUserMedia', { configurable: true, writable: true,
        value: async function nativeMicrophone() {
            window.__nativeMicrophones += 1;
            throw new DOMException('No microphone in tests', 'NotAllowedError');
        } });
    // The fixture's microphone, an oscillator the engine's own MediaRecorder records, held by navigator itself: WebKit
    // may drop a property written on its MediaDevices wrapper and answer the next read with a fresh one.
    const media = {
        async getUserMedia() {
            window.__microphones += 1;
            const context = new Context();
            const tone = context.createOscillator();
            const out = context.createMediaStreamDestination();
            tone.connect(out);
            tone.start();
            return out.stream;
        },
    };
    Object.defineProperty(navigator, 'mediaDevices', { value: media, configurable: true });
    // What dictation hands to the network, kept where it is handed over (WebKit's driver shows no Blob body on the
    // wire): the recording itself (`sent_audio`).
    window.__sentAudio = [];
    const send = window.fetch;
    window.fetch = function (resource, init) {
        const body = init?.body;
        if (body instanceof Blob && String(resource?.url ?? resource).includes('/whisper-voice/transcribe'))
            window.__sentAudio.push(body);
        return send.apply(this, arguments);
    };
    const voices = [
        { voiceURI: 'v-local', name: 'Local Anna', lang: 'en-US', localService: true },
        { voiceURI: 'v-net', name: 'Online Ben', lang: 'en-US', localService: false },
    ];
    let current = null;
    window.__spoken = [];
    window.__cancels = 0;
    const synth = {
        getVoices: () => voices,
        speak(utterance) { window.__spoken.push({ text: utterance.text, voice: utterance.voice?.voiceURI }); current = utterance; },
        cancel() { current = null; window.__cancels += 1; },
        addEventListener() {}, removeEventListener() {},
    };
    window.__finishSpeech = () => { const done = current; current = null; done?.onend?.(); };
    Object.defineProperty(window, 'speechSynthesis', { value: synth, configurable: true });
    window.SpeechSynthesisUtterance = function SpeechSynthesisUtterance(text) { this.text = text; };
})();"""


def _item(key, **extra):
    skill, ident = key.split(":")
    return {"key": key, "skill": skill, "skill_label": skill.replace("_", " ").title(), "id": ident, "label": ident,
            "title": "", "icon": "", "order": 0, "revision": "r1", "render": {"kind": "declarative", "url": ""}, **extra}


def projection(state):
    rows = []
    if state.get("whisper"):
        rows.append(_item("whisper-voice:stt", provides="stt", runtime="server", label="Whisper", skill_label="Whisper",
                          destination="host", route_url=TRANSCRIBE, formats=["audio/webm", "audio/mp4", "audio/wav"],
                          max_bytes=393216, max_seconds=60))
    if state.get("device_voice"):
        rows.append(_item("device_voice:device_voice", provides="tts", runtime="client", label="Device voice",
                          destination="device", render={"kind": "host", "url": TTS_URL}))
    voice = state["voice"]
    return {"contributions": rows, "offers": {"stt": []}, "icons": [], "problems": {},
            "preferences": {"voice": dict(voice), "contributions": {"hidden": [], "order": []}},
            "voice": {kind: {"key": voice[kind], "available": any(row["key"] == voice[kind] for row in rows),
                             "reason": ""} for kind in ("stt", "tts")}}


HISTORY = {"messages": [
    {"role": "user", "text": "What do we need?", "chat_id": 1, "source": "web", "ts": "2026-10-17T09:00:00Z",
     "history_id": "h-0", "row_address": "row:1@2026-10-17T09:00:00Z#aaaaaaaaaaaa"},
    {"role": "assistant", "text": "Milk and bread.\n\n```\nnpm test\n```\n\nThat is all.", "chat_id": 1,
     "ts": "2026-10-17T09:00:20Z", "history_id": "h-1", "row_address": "row:1@2026-10-17T09:00:20Z#bbbbbbbbbbbb"},
], "progress": [], "profile_scope": PREVIEW_SCOPE}  # the profile the document proves


def open_app(ui, *, width, scheme, state):
    page = ui["page"]
    state.setdefault("voice", {"stt": "", "tts": "", "tts_voice": ""})
    state.setdefault("uploads", [])
    state.setdefault("held", [])
    state.setdefault("prefs", [])
    origin = urlparse(ui["url"]).netloc
    page.add_init_script(FAKES)
    page.route("**/*", lambda route: route.fallback()
               if urlparse(route.request.url).netloc == origin else route.abort())
    page.route("**/api/ui/contributions*", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps(projection(state))))
    page.route("**/api/chat/history*", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps(HISTORY)))

    def preferences(route):
        if route.request.method != "POST":
            return route.fallback()
        payload = route.request.post_data_json
        state["prefs"].append(payload)
        state["voice"].update(payload.get("voice", {}))
        route.fulfill(content_type="application/json", body=json.dumps({"ok": True, "voice": state["voice"]}))
    page.route("**/api/ui/preferences", preferences)

    def extension(route):
        path = urlparse(route.request.url).path
        if path == TTS_URL:
            route.fulfill(content_type="text/javascript",
                          body=(ROOT / "skills/device_voice/ui/tts.js").read_text(encoding="utf-8"))
        elif path == TRANSCRIBE and route.request.method == "POST":
            body = route.request.post_data_buffer or b""
            content_type = route.request.headers.get("content-type", "")
            state["uploads"].append((content_type, len(body), hashlib.sha256(body).hexdigest()))
            if state.get("hold"):
                state["held"].append(route)
            else:
                route.fulfill(content_type="application/json", body=json.dumps({"text": state.get("words", "oat milk")}))
        else:
            route.fulfill(status=404, body="")
    page.route("**/api/extensions/**", extension)
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(color_scheme=scheme)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#chat-input", state="attached")
    return page


def no_page_scroll(page):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no horizontal page scroll"


def wait_until(predicate, page, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        page.wait_for_timeout(50)
