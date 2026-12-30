"""Shared Calls browser fixture helper for Playwright tests."""
from __future__ import annotations

import asyncio
import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from tests import _voice_ui_helper as voice
from tests._shared import answer_projects

ROOT = Path(__file__).resolve().parents[1]
ASSETS = "/api/extensions/live_conversation/ui/synthetic/ui/"
CALL_ID = "a" * 32

FAKES = r"""(() => {
    window.__callFixture = { microphones: 0, enumerations: 0, stopped: 0, sent: [], sockets: [], tracks: [], contexts: [] };
    const fixture = window.__callFixture;
    class Track extends EventTarget {
        constructor() { super(); this.kind = 'audio'; this.enabled = true; this.readyState = 'live'; }
        stop() { this.readyState = 'ended'; fixture.stopped++; }
        getSettings() { return { sampleRate: 24000, channelCount: 1 }; }
    }
    const media = {
        async getUserMedia() {
            fixture.microphones++;
            const track = new Track();
            fixture.tracks.push(track);
            return { getTracks: () => [track], getAudioTracks: () => [track], getVideoTracks: () => [] };
        },
        async enumerateDevices() { fixture.enumerations++; return [
            {kind:'audioinput',deviceId:'test-mic',label:'Synthetic microphone'},
            {kind:'audiooutput',deviceId:'test-speaker',label:'Synthetic speaker'},
            {kind:'videoinput',deviceId:'test-camera',label:'Synthetic camera'},
        ]; },
        addEventListener() {}, removeEventListener() {},
    };
    Object.defineProperty(navigator, 'mediaDevices', { value: media, configurable: true });
    class Context {
        constructor() { this.sampleRate = 24000; this.destination = {}; this.state = 'running'; fixture.contexts.push(this); }
        get audioWorklet() { return { addModule: async () => {} }; }
        resume() { return Promise.resolve(); }
        close() { this.state = 'closed'; return Promise.resolve(); }
        createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
        createAnalyser() { return {fftSize:512,getFloatTimeDomainData(samples) { samples.fill(.05); }}; }
        createOscillator() { return {frequency:{value:0},connect() { return {connect() {}}; },start() {},stop() {}}; }
        createGain() { return {gain:{value:0}}; }
        get currentTime() { return 0; }
        setSinkId(value) { this.sinkId = value; return Promise.resolve(); }
    }
    window.AudioContext = Context;
    Object.defineProperty(HTMLMediaElement.prototype, 'srcObject', {configurable:true,
        get() {return this.__testStream || null;}, set(stream) {this.__testStream = stream;}});
    HTMLMediaElement.prototype.play = async function() {};
    window.AudioWorkletNode = class {
        constructor() { this.port = { postMessage() {}, close() {}, onmessage: null }; fixture.port = this.port; }
        connect() {} disconnect() {}
    };
    const NativeSocket = window.WebSocket;
    window.WebSocket = class {
        static OPEN = 1; static CONNECTING = 0; static CLOSED = 3; static CLOSING = 2;
        constructor(url, protocols) {
            if (!String(url).includes('/ws/call/')) return new NativeSocket(url, protocols);
            this.readyState = 0; this.bufferedAmount = 0; fixture.sockets.push(this);
            setTimeout(() => { this.readyState = 1; this.onopen?.({}); }, 0);
        }
        send(raw) {
            if (typeof raw !== 'string') return;
            const data = JSON.parse(raw); fixture.sent.push(data);
            if (data.type === 'hello') this.emit({ type: 'state', state: 'live', reason: '' });
        }
        emit(data) { this.onmessage?.({ data: JSON.stringify(data) }); }
        close() { this.readyState = 3; }
    };
})();"""


def open_call_ui(ui, monkeypatch, *, width, scheme, engine="openai", enabled=True, offered=True, projects=(), refusal="",
                 registered=None, config_state_dir=None):
    state = {"whisper": True, "voice": {"stt": "whisper-voice:stt", "tts": "", "tts_voice": ""}}
    projection = voice.projection
    include_call = False

    def contributions(value):
        result = projection(value)
        if include_call:
            result["contributions"].append(voice._item("live_conversation:call", provides="conversation",
                runtime="client", destination="host", render={"kind": "host", "url": ASSETS + "index.js"}))
        return result
    monkeypatch.setattr(voice, "projection", contributions)
    monkeypatch.setattr(voice, "FAKES", FAKES)
    page = voice.open_app(ui, width=width, scheme=scheme, state=state)
    posts = []
    from skills.live_conversation.plugin import DEFAULTS, model_json, register
    registrations = [('gemini_live', 'gemini'), ('grok_realtime', 'grok'), ('openai_realtime', 'openai')]
    catalogs = []
    for skill, name in registrations:
        catalog = importlib.import_module(f'skills.{skill}.plugin').CATALOG
        catalogs.append({'id': f'{skill}:{name}', 'label': catalog.label, 'privacy': catalog.privacy,
                         'models': [model_json(model) for model in catalog.models]})
    selected = next(item for item in catalogs if item['id'].endswith(':' + engine))
    config = {**DEFAULTS, "enabled": enabled, "offered": offered and enabled, "provider": selected['id'],
              "catalogs": catalogs, "selected_model": next(model for model in selected['models'] if model['default'])}
    ui["call_config"] = config
    ui["call_reads"] = []
    ui['call_saves'] = []
    sections = []
    routes = {}

    class API:
        def get_state_dir(self):
            return str(config_state_dir) if config_state_dir is not None else '/tmp/synthetic-call-state-unused'

        def register_route(self, name, handler, **_kwargs):
            routes[name] = handler

        def register_live_conversation(self, *_args, **_kwargs):
            pass

        def register_settings_section(self, section_id, title, *, schema):
            sections.append({'skill': 'live_conversation', 'section_id': section_id, 'title': title, 'render': schema})

    register(API())
    page.route('**/api/extensions', lambda route: route.fulfill(content_type='application/json',
        body=json.dumps({'live': {'settings_sections': sections}, 'skills': []})))

    def extension(route):
        path = urlparse(route.request.url).path
        if path.startswith(ASSETS):
            relative = path.removeprefix(ASSETS)
            source = ROOT / "skills/live_conversation/ui" / relative
            assert source.is_relative_to(ROOT / "skills/live_conversation/ui") and source.is_file()
            route.fulfill(content_type="text/css" if source.suffix == ".css" else "text/javascript",
                          body=source.read_text(encoding="utf-8"))
        elif path == "/api/extensions/live_conversation/config":
            ui["call_reads"].append(route.request.method)
            if route.request.method == 'POST':
                payload = route.request.post_data_json
                ui['call_saves'].append(payload)
                if config_state_dir is not None:
                    def validate():
                        async def body():
                            return payload
                        return asyncio.run(routes['config'](SimpleNamespace(method='POST', json=body)))
                    # Playwright runs its sync route callback on its own event loop.
                    with ThreadPoolExecutor(max_workers=1) as server:
                        response = server.submit(validate).result(timeout=5)
                    route.fulfill(status=response.status_code, content_type='application/json', body=response.body)
                    return
                if error := ui.get('call_save_error'):
                    if isinstance(error, dict):
                        route.fulfill(status=error['status'], json=error['body'])
                    else:
                        route.fulfill(status=500, json={'error': error})
                    return
                config.update(payload)
                selected = next(item for item in catalogs if item['id'] == config['provider'])
                config['selected_model'] = next(model for model in selected['models']
                    if (model['id'] == config['model'] if config['model'] else model['default']))
                config['offered'] = config['enabled'] and offered
            route.fulfill(status=503 if ui.get("call_read_error") else 200,
                          content_type="application/json", body=json.dumps(config))
        else:
            route.fallback()
    page.route("**/api/extensions/live_conversation/**", extension)

    def admit(route):
        posts.append(route.request.post_data_json)
        if refusal:
            route.fulfill(status=400, content_type="application/json", body=json.dumps({
                "ok": False, "code": refusal, "error": "The selected engine needs a credential."}))
            return
        route.fulfill(content_type="application/json", body=json.dumps({
            "call_id": CALL_ID, "ws_path": "/ws/call/" + CALL_ID, "vision": engine != "grok"}))
    page.route("**/api/call/open", admit)
    if projects:
        page.route("**/api/projects*", lambda route: answer_projects(route, registered or projects))
        page.route("**/api/state", lambda route: route.fulfill(content_type="application/json", body=json.dumps({
            "supervisor_ready": True, "projects": list(projects), "active_chat_activities": [],
            "active_chat_activities_complete": True})))
    # The production host serves /static/modules only. The generic fixture
    # server also exposes its web root; reject that accidental second module
    # identity so a feature cannot acquire an independent media lease.
    page.route("**/modules/**", lambda route: route.fulfill(status=404, body="Not served by the host")
               if urlparse(route.request.url).path.startswith("/modules/") else route.fallback())
    include_call = True
    ui["errors"].watch(page)
    page.reload()
    page.wait_for_selector("#chat-input")
    return page, posts
