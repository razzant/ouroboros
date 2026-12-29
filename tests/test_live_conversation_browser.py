"""Approved Talk A against the real SPA and loaded feature assets.

All sockets/media are synthetic page objects; no getUserMedia, device, provider
or runtime is used. Run with the unchanged safe_test launcher and UI opt-in.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest
from tests import test_voice_browser as voice
from tests import test_subscription_setup_browser as browser
from tests._shared import answer_projects
from tests._shell_navigation import close_place, open_nav

subscription_ui = browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]
ROOT = Path(__file__).resolve().parents[1]
ASSETS = "/api/extensions/live_conversation/ui/synthetic/ui/"
CALL_ID = "a" * 32


@pytest.fixture
def visible_call_ui(monkeypatch):
    """Native tab visibility needs a window; headless Chromium keeps every page visible."""
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1 to run the browser flow")
    adapter = ROOT / "web/tests/fixtures/call_native_visibility.cjs"
    monkeypatch.setenv("NODE_OPTIONS", f"--require {json.dumps(str(adapter))}")
    playwright = pytest.importorskip("playwright.sync_api")
    launch = playwright.BrowserType.launch
    monkeypatch.setattr(playwright.BrowserType, "launch",
                        lambda self, **options: launch(self, **{**options, "headless": False}))
    # The shorthand browser.new_page owns a one-page context. Use an explicit
    # context so the second page really is another tab of the same window.
    monkeypatch.setattr(playwright.Browser, "new_page",
                        lambda self, **options: self.new_context(**options).new_page())
    yield from browser.subscription_ui.__wrapped__()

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
    registrations = [('gemini_live','gemini'),('grok_realtime','grok'),('openai_realtime','openai')]
    catalogs = []
    for skill, name in registrations:
        catalog = importlib.import_module(f'skills.{skill}.plugin').CATALOG
        catalogs.append({'id':f'{skill}:{name}', 'label':catalog.label, 'privacy':catalog.privacy,
                         'models':[model_json(model) for model in catalog.models]})
    selected = next(item for item in catalogs if item['id'].endswith(':' + engine))
    config = {**DEFAULTS, "enabled": enabled, "offered": offered and enabled, "provider": selected['id'],
              "catalogs":catalogs, "selected_model": next(model for model in selected['models'] if model['default'])}
    ui["call_config"] = config
    ui["call_reads"] = []
    ui['call_saves'] = []
    sections = []
    routes = {}
    class API:
        def get_state_dir(self): return str(config_state_dir) if config_state_dir is not None else '/tmp/synthetic-call-state-unused'
        def register_route(self, name, handler, **_kwargs): routes[name] = handler
        def register_live_conversation(self, *_args, **_kwargs): pass
        def register_settings_section(self, section_id, title, *, schema):
            sections.append({'skill':'live_conversation','section_id':section_id,'title':title,'render':schema})
    register(API())
    page.route('**/api/extensions', lambda route: route.fulfill(content_type='application/json',
        body=json.dumps({'live':{'settings_sections':sections}, 'skills':[]})))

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


@pytest.mark.parametrize("width,scheme", [(360, "dark"), (1280, "light")])
@pytest.mark.parametrize("engine", ["gemini", "grok", "openai"])
def test_talk_a_real_composer_and_loaded_feature(subscription_ui, monkeypatch, width, scheme, engine):
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=width, scheme=scheme, engine=engine)
    field = page.locator("#page-chat #chat-input")
    talk = page.locator("#page-chat [data-call-entry='talk']")
    talk.wait_for()
    try:
        field.press("Enter")
        assert not posts and page.evaluate("window.__callFixture.microphones") == 0
        before = talk.bounding_box()
        radius = page.locator('#page-chat .chat-field').evaluate("node => getComputedStyle(node).borderRadius")
        field.fill("draft")
        send = page.locator("#page-chat .chat-send-inline")
        assert send.inner_text().strip() == "Send"
        assert abs(send.bounding_box()["width"] - before["width"]) < 1
        field.fill("")
        page.locator("#chat-file-input").set_input_files({"name": "synthetic.txt", "mimeType": "text/plain", "buffer": b"synthetic"})
        assert send.inner_text().strip() == "Send"
        page.locator(".attach-badge button").click()
        talk.wait_for()
        browser.capture(page, f"live-talk-{engine}-{width}-{scheme}")
        talk.click()
        page.wait_for_function("document.querySelector('#page-chat .chat-input-wrap')?.dataset.callActive === 'true'")
        page.wait_for_function("window.__callFixture.sent.some(x => x.type === 'hello')")
        assert len(posts) == 1 and posts[0]["chat_id"] == 1
        assert page.locator("#page-chat [data-composer-voice]").is_hidden()
        assert page.evaluate("window.__callFixture.microphones") == 1
        # Show follows what this page can capture, never the engine's own sight: a blind route (grok) still takes a
        # shared screen or camera and reads the exact saved frame (owner 27.10), so no engine hides Show or explains a
        # refusal (call.js `vision`).
        assert page.locator(".call-show").is_visible()
        assert page.locator(".call-vision-note").count() == 0
        browser.capture(page, f"live-voice-{engine}-{width}-{scheme}")
        assert page.locator('.call-glass').evaluate("node => getComputedStyle(node).borderRadius") == radius
        page.locator('.call-size').click()
        page.wait_for_function("!document.querySelector('#page-chat .chat-input-wrap').dataset.callMove")
        end = page.locator('.call-end').bounding_box()
        assert end and end['x'] >= 0 and end['x'] + end['width'] <= width and end['y'] + end['height'] <= 800
        browser.capture(page, f"live-big-{engine}-{width}-{scheme}")
        page.locator('.call-size').click()
        page.wait_for_function("!document.querySelector('#page-chat .call-lifted')")
        page.locator(".call-keyboard").click()
        assert page.locator('#page-chat .chat-plus-btn').is_visible() == (width > 360)
        draft = "Keep this draft: Обычный nano, tools & memory.\nA second line that must survive End."
        field.fill(draft)
        assert page.locator('#page-chat .chat-field').evaluate("node => getComputedStyle(node).borderRadius") == radius
        assert page.locator('.call-glass').evaluate("node => getComputedStyle(node).borderRadius") == radius
        assert page.locator('#page-chat .chat-text-row').evaluate("node => node.scrollWidth <= node.clientWidth"), "call controls fit their row"
        end = page.locator('.call-end').bounding_box()
        assert end and end['x'] >= 0 and end['x'] + end['width'] <= width and end['y'] + end['height'] <= 800
        page.evaluate("""() => {
            const socket = window.__callFixture.sockets.at(-1);
            socket.emit({type:'caption',speaker:'owner',text:'wrong phrase',final:false,item_id:'one',replace:true});
            socket.emit({type:'caption',speaker:'owner',text:'Corrected phrase with a long project name — 2302258.',final:true,item_id:'one',replace:true});
        }""")
        voice.no_page_scroll(page)
        browser.capture(page, f"live-keyboard-{engine}-{width}-{scheme}")
        page.locator(".call-end").click()
        page.wait_for_function("document.querySelector('#page-chat .chat-input-wrap')?.dataset.callActive === 'false'")
        assert field.input_value() == draft
        page.locator("#page-chat .voice-mic").wait_for(state="visible")
        assert page.locator('#page-chat .chat-plus-btn').is_visible()
        assert page.evaluate("window.__callFixture.stopped") > 0
        assert page.evaluate("window.__callFixture.sent.some(x => x.type === 'bye')")
        voice.no_page_scroll(page)
        browser.capture(page, f"live-ended-{engine}-{width}-{scheme}")
    finally:
        evidence = os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT")
        if evidence:
            target = Path(evidence) / "live-ui"
            target.mkdir(parents=True, exist_ok=True)
            (target / f"{engine}-{width}-{scheme}.json").write_text(json.dumps({
                "synthetic_only": True, "posts": posts,
                "state": page.evaluate("({microphones: __callFixture.microphones, stopped: __callFixture.stopped, sent: __callFixture.sent})"),
                "page_errors": subscription_ui["errors"],
            }, indent=2))


def test_beta_off_has_no_talk_or_media(subscription_ui, monkeypatch):
    from playwright.sync_api import expect
    from ouroboros.skill_builtin import default_on_names
    assert {'live_conversation', 'gemini_live', 'grok_realtime', 'openai_realtime'} <= set(default_on_names(ROOT / 'skills'))
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=360, scheme="dark", enabled=False)
    page.wait_for_timeout(500)
    assert page.locator("[data-call-entry='talk']").count() == 0
    page.locator("#chat-input").press("Enter")
    assert not posts and page.evaluate("window.__callFixture.microphones") == 0
    open_calls_settings(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    expect(form.locator('[name="enabled"]')).not_to_be_checked()
    expect(form.locator('[name="provider"] option')).to_have_count(3)
    assert not posts and not subscription_ui['call_saves']
    assert page.evaluate('__callFixture.microphones') == 0


def test_unavailable_offer_has_no_talk_until_server_confirms_it(subscription_ui, monkeypatch):
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=360, scheme='light', offered=False)
    page.wait_for_timeout(500)
    assert page.locator("[data-call-entry='talk']").count() == 0
    assert not posts and page.evaluate('__callFixture.microphones') == 0
    subscription_ui['call_config']['offered'] = True
    page.evaluate("window.dispatchEvent(new Event('ouro:settings-updated'))")
    page.locator("[data-call-entry='talk']").wait_for()


def start_call(page, room="#page-chat"):
    page.locator(f"{room} [data-call-entry='talk']").click()
    page.wait_for_function("window.__callFixture.sent.some(x => x.type === 'hello')")
    page.locator(f"{room} .call-state").filter(has_text="Listening").wait_for()


def assert_live(page):
    assert page.evaluate("""() => {
        const f = __callFixture;
        return f.stopped === 0 && f.tracks[0].readyState === 'live'
            && f.contexts[0].state === 'running' && f.sockets[0].readyState === 1
            && !f.sent.some(x => x.type === 'bye');
    }""")


def assert_ended(page):
    page.wait_for_function("window.__callFixture.sent.some(x => x.type === 'bye')")
    assert page.evaluate("""() => {
        const f = __callFixture;
        return f.stopped > 0 && f.contexts[0].state === 'closed' && f.sockets[0].readyState === 3;
    }""")


@pytest.mark.parametrize("width,scheme", [(360, "dark"), (1280, "light")])
def test_long_captions_read_whole_while_the_call_goes_on(subscription_ui, monkeypatch, width, scheme):
    from playwright.sync_api import expect
    # Fewer characters than a peer's control may carry bytes, more UTF-8 bytes than that; one token never breaks.
    said = "Синтетическая длинная реплика владельца 🐍. " * 400
    answered = "Синтетический длинный ответ Ouroboros 🐍. " * 400 + "https://example.com/" + "синтетика" * 200
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=width, scheme=scheme, engine="gemini")
    start_call(page)
    page.evaluate("""([said, answered]) => {
        const socket = __callFixture.sockets.at(-1);
        socket.emit({type:'caption',speaker:'owner',text:said,final:true,item_id:'owner-long',replace:false});
        socket.emit({type:'turn',turn:'answering'});
        socket.emit({type:'caption',speaker:'ouroboros',text:answered,final:true,item_id:'answer-long',replace:false});
        socket.emit({type:'turn',turn:'idle'});
    }""", [said, answered])
    assert_live(page)
    expect(page.locator("#page-chat .call-state")).to_have_text("Listening")
    page.locator("#page-chat .call-card-head").click()
    text = page.locator("#page-chat .call-line.call-caption .call-line-text")
    assert text.evaluate_all("nodes => nodes.map(node => node.textContent)") == [said, answered]
    assert page.locator("#page-chat .call-card").evaluate("node => node.scrollWidth <= node.clientWidth"), "words wrap inside the card"
    voice.no_page_scroll(page)
    browser.capture(page, f"live-long-transcript-{width}-{scheme}")
    last = page.locator("#page-chat .call-line.call-caption").last
    last.evaluate("node => node.scrollIntoView({block: 'end'})")
    browser.capture(page, f"live-long-transcript-end-{width}-{scheme}")
    end = page.locator("#page-chat .call-end").bounding_box()
    assert end and end["x"] >= 0 and end["x"] + end["width"] <= width and end["y"] + end["height"] <= 800, "End stays in reach"
    page.locator("#page-chat .call-mute").click()
    expect(page.locator("#page-chat .call-state")).to_have_text("Muted")
    page.locator("#page-chat .call-mute").click()
    expect(page.locator("#page-chat .call-state")).to_have_text("Listening")
    assert_live(page)
    page.locator("#page-chat .call-end").click()
    assert_ended(page)
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()


def test_one_answer_keeps_its_words_and_place_and_a_cut_shows_at_once(subscription_ui, monkeypatch):
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme="light", engine="gemini")
    start_call(page)
    seen = page.evaluate("""async assets => {
        const { encodeFrame } = await import(assets + 'call_worklet.js');
        const socket = __callFixture.sockets.at(-1), bar = document.querySelector('#page-chat .call-capsule');
        const wave = bar.querySelector('.call-wave');
        const frame = () => new Promise(done => requestAnimationFrame(() => {
            const task = new MessageChannel(); task.port1.onmessage = done; task.port2.postMessage(0); }));
        const seen = [], starts = {};
        // The wave's first painted column, once in a phase that lasts.
        const start = (phase) => {
            const { width, height } = wave, { data } = wave.getContext('2d').getImageData(0, 0, width, height);
            const painted = x => Array.from({ length: height }, (_, y) => data[(y * width + x) * 4 + 3]).some(alpha => alpha >= 8);
            starts[phase] = Array.from({ length: width }, (_, x) => x).find(painted);
        };
        const look = (phase) => {
            const words = bar.querySelector('.call-state').textContent, line = bar.querySelector('.call-sub').textContent;
            const clock = bar.querySelector('.call-time').getBoundingClientRect();
            seen.push({ phase, words: words + ' / ' + line, clock: [clock.x, clock.y].map(Math.round).join() });
        };
        const level = (playing, mic, epoch) => __callFixture.port.onmessage({
            data: { type: 'level', mic, out: playing ? .18 : 0, playing, epoch } });
        const during = async (phase, ms, playing, mic, epoch = 0) => {
            const end = performance.now() + ms;
            do { level(playing, mic, epoch); await frame(); look(phase); } while (performance.now() < end);
        };
        const voice = (final, text, item_id = 'question') => socket.emit({ type: 'caption', speaker: 'owner', text, final, item_id });
        const sounds = (item_id, epoch = 0) => {  // the first frame of an answer's sound reaches the page
            socket.emit({ type: 'caption', speaker: 'ouroboros', text: '', final: false, item_id, stream: 1, epoch });
            socket.onmessage({ data: encodeFrame({ kind: 2, epoch, rate: 24000, stream: 1, pcm: new Int16Array(480) }) });
        };
        await during('rest', 200, false, 0); start('rest');
        await during('owner', 400, false, .3); start('owner');
        voice(true, 'A synthetic question.'); socket.emit({ type: 'turn', turn: 'awaiting' });
        await during('closing', 1300, false, 0);
        await during('thinking', 100, false, 0); start('thinking');
        voice(false, ' And more');  // an unfinished caption, and a microphone that hears a voice throughout
        socket.emit({ type: 'turn', turn: 'answering' }); sounds('first');
        await during('start', 100, true, .3);
        for (const gap of [40, 360]) { await during('answer', gap, false, .3); await during('answer', 150, true, .3); }
        await during('answer', 1100, false, 0);
        voice(false, ' And a word');  // in a long silence of the answer, from a microphone that hears nothing
        await during('answer', 100, false, 0); await during('answer', 150, true, .3); start('answer');
        socket.emit({ type: 'flush', epoch: 1 });
        await frame(); look('cut');
        await during('after', 200, true, .3);  // playback measured before the flush
        await during('closing', 1100, false, 0, 1);
        await during('quiet cut', 100, false, 0, 1);
        const another = () => { for (const turn of ['idle', 'answering']) socket.emit({ type: 'turn', turn }); };
        another(); sounds('second', 1); await during('start', 100, true, 0, 1);
        another(); await during('answer', 100, true, 0, 1);  // a third answer's turn, under the second one's sound
        await during('ending', 300, false, 0, 1); await during('thinking', 100, false, 0, 1);
        sounds('third', 1);
        await during('start', 100, true, 0, 1);
        await during('answer', 400, false, 0, 1); await during('answer', 100, true, 0, 1);
        voice(false, 'Stop', 'another question');  // the first words can come before the flush, over the answer
        socket.emit({ type: 'flush', epoch: 2 });  // somebody else interrupts: this microphone is silent
        await frame(); look('quiet cut');
        await during('quiet cut', 200, false, 0, 2);
        voice(false, ', please', 'another question');  // the next ones: an answer to them is awaited
        await during('thinking', 200, false, 0, 2);
        voice(true, 'Stop, please.', 'another question');  // finished before the cut answer's turn closes
        socket.emit({ type: 'turn', turn: 'idle' });
        await during('thinking', 200, false, 0, 2);
        another(); sounds('fourth', 2);
        socket.emit({ type: 'flush', epoch: 3 });  // cut before any of it was heard
        await during('quiet cut', 100, false, 0, 3);
        socket.emit({ type: 'turn', turn: 'idle' });
        socket.emit({ type: 'caption', speaker: 'ouroboros', text: 'A synthetic ans', final: true, item_id: 'fourth' });
        voice(true, 'Never mind.', 'one more question');
        await during('thinking', 100, false, 0, 3);
        return { seen, starts };
    }""", ASSETS)
    seen, starts = seen["seen"], seen["starts"]
    words = {}
    for row in seen:
        words.setdefault(row["phase"], set()).add(row["words"])
    yours = "Listening / You’re speaking"
    assert words["owner"] <= {yours, "Listening / Speak whenever you’re ready"} and yours in words["owner"]
    assert words["thinking"] == {"Thinking / "}
    assert words["answer"] == {"Ouroboros / Speaking"}
    assert words["cut"] == words["after"] == {yours}
    assert words["rest"] == {"Listening / Speak whenever you’re ready"}
    assert words["quiet cut"] == {"Listening / "}, "the words that cut it may be on their way: no invitation yet"
    assert len({row["clock"] for row in seen}) == 1, "the clock stands still under changing words"
    assert set(starts) == {"owner", "thinking", "answer", "rest"}
    assert max(starts.values()) - min(starts.values()) <= 2, f"so does the wave's beginning: {starts}"
    page.locator("#page-chat .call-end").click()
    assert_ended(page)
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()


def test_the_clock_has_one_place_in_a_narrow_window_in_german_and_under_a_pinned_wording(subscription_ui, monkeypatch):
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=820, scheme="light", engine="gemini")
    change, _ = _call_locale(page)
    start_call(page)
    german = {"Listening": "Hört aufmerksam zu", "Thinking": "Denkt darüber nach", "Ouroboros": "Ouroboros"}
    pinned = {"Thinking\u001f.call-state": "Weighs every word you have said"}
    seen = {}
    for name, width, tag, words in (("narrow", 820, "en", {}), ("german", 820, "de", german), ("pinned", 1280, "en", pinned)):
        page.set_viewport_size({"width": width, "height": 800})
        change(tag, words)
        seen[name] = page.evaluate("""async name => {
            const socket = __callFixture.sockets.at(-1), bar = document.querySelector('#page-chat .call-capsule');
            const seen = [];
            const look = async (playing, wait = 0) => {
                __callFixture.port.onmessage({ data: { type: 'level', mic: 0, out: playing ? .18 : 0, playing, epoch: 0 } });
                await new Promise(done => setTimeout(done, wait));
                for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
                seen.push([bar.querySelector('.call-state').textContent, Math.round(bar.querySelector('.call-time').getBoundingClientRect().x)]);
            };
            await look(false);
            socket.emit({ type: 'caption', speaker: 'owner', text: 'A synthetic question.', final: true, item_id: name });
            await look(false);
            socket.emit({ type: 'turn', turn: 'answering' });
            await look(true);
            socket.emit({ type: 'turn', turn: 'idle' });
            await look(false, 400);
            return seen;
        }""", name)
        listening, thinking = words.get("Listening", "Listening"), words.get("Thinking", "Thinking")
        thinking = words.get("Thinking\u001f.call-state", thinking)
        assert [said for said, _ in seen[name]] == [listening, thinking, "Ouroboros", listening]
    assert {name: len({x for _, x in looks}) for name, looks in seen.items()} == dict.fromkeys(seen, 1), seen
    page.locator("#page-chat .call-end").click()
    assert_ended(page)
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()


@pytest.mark.parametrize("reason", ["pagehide", "panic", "device_loss", "server_stop"])
def test_call_lifecycle_ends_capture_playback_and_socket(subscription_ui, monkeypatch, reason):
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme="light")
    start_call(page)
    assert_live(page)
    page.evaluate("""reason => {
        if (reason === 'server_stop') __callFixture.sockets[0].emit({type:'state', state:'closed', reason:'owner_stop'});
        else if (reason === 'device_loss') __callFixture.tracks[0].dispatchEvent(new Event('ended'));
        else window.dispatchEvent(new Event(reason === 'panic' ? 'ouro:panic' : 'pagehide'));
    }""", reason)
    assert_ended(page)
    assert not subscription_ui["errors"]


def test_background_document_keeps_call_until_pagehide(visible_call_ui, monkeypatch):
    page, _ = open_call_ui(visible_call_ui, monkeypatch, width=1280, scheme="light")
    start_call(page)
    # Native browser tab visibility, without overriding document.hidden or dispatching visibilitychange.
    other = page.context.new_page()
    try:
        other.goto("about:blank")
        other.bring_to_front()
        page.wait_for_function("document.hidden === true", polling=100, timeout=5000)
        assert_live(page)
        page.bring_to_front()
        page.wait_for_function("document.hidden === false", polling=100)
        assert_live(page)
        page.evaluate("window.dispatchEvent(new Event('pagehide'))")
        assert_ended(page)
    finally:
        other.close()


def test_failed_config_reads_keep_call_and_confirmed_off_ends_it(subscription_ui, monkeypatch):
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme="light")
    start_call(page)
    subscription_ui["call_read_error"] = True
    for trigger in ["focus", "visibilitychange", "ouro:settings-updated"]:
        count = len(subscription_ui["call_reads"])
        page.evaluate("""trigger => (trigger === 'visibilitychange' ? document : window)
            .dispatchEvent(new Event(trigger))""", trigger)
        voice.wait_until(lambda: len(subscription_ui["call_reads"]) > count, page)
        assert_live(page)
    subscription_ui["call_read_error"] = False
    # A successful still-on response stays quiet too.
    count = len(subscription_ui["call_reads"])
    page.evaluate("window.dispatchEvent(new Event('ouro:settings-updated'))")
    voice.wait_until(lambda: len(subscription_ui["call_reads"]) > count, page)
    assert_live(page)
    subscription_ui["call_config"]["enabled"] = False
    page.evaluate("window.dispatchEvent(new Event('ouro:settings-updated'))")
    assert_ended(page)
    assert page.locator("[data-call-entry='talk']").count() == 0


@pytest.mark.parametrize("code", ["credential", "missing_credential"])
def test_missing_key_sheet_opens_settings(subscription_ui, monkeypatch, code):
    from playwright.sync_api import expect
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme="light", refusal=code)
    page.locator("[data-call-entry='talk']").click()
    expect(page.locator(".call-state")).to_have_text("The selected engine needs a credential.")
    expect(page.locator(".call-action").first).to_have_text("Open Settings")
    assert len(posts) == 1 and page.evaluate("__callFixture.stopped") > 0
    page.locator(".call-action").first.click()
    expect(page.locator("#page-settings")).to_be_visible()
    assert page.evaluate("__callFixture.sockets.length") == 0


@pytest.mark.parametrize("from_reference", [False, True], ids=["sidebar", "outside-sidebar"])
def test_project_call_names_and_reveals_its_room_across_navigation(subscription_ui, monkeypatch, from_reference):
    from playwright.sync_api import expect
    projects = [{"id": "voice-room", "name": "Voice project", "chat_id": 71, "lifecycle": "active"},
                {"id": "other-room", "name": "Other project", "chat_id": 72, "lifecycle": "active"}]
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme="light",
                               projects=projects[1:] if from_reference else projects, registered=projects)
    if from_reference:
        page.evaluate("project => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project}}))", projects[0])
    else:
        page.locator('.nav-project-row[data-project-id="voice-room"]').click()
    room = "#panel-pchat-voice-room"
    start_call(page, room)
    retained = page.locator(room).element_handle()
    assert posts[-1]["chat_id"] == 71
    open_nav(page, "settings")
    mark = page.locator(".call-mark")
    expect(mark).to_be_visible()
    expect(mark.locator(".call-mark-room")).to_have_text("Voice project")
    assert_live(page)
    mark.locator(".call-mark-open").click()  # the window closes over the very room, whose header names the way back
    page.wait_for_function("() => !document.querySelector('.place-window:is(.open, [data-leaving])')")
    expect(page.locator(room)).to_be_visible()
    expect(page.locator("#project-panel [data-shell-back]")).to_have_attribute("aria-label", re.compile("^Back to Settings"))
    expect(mark).to_be_hidden()
    page.locator('.nav-project-row[data-project-id="other-room"]').click()
    expect(page.locator(room)).to_be_hidden()
    other = page.locator("#panel-pchat-other-room")
    other.locator("[data-call-entry='talk']").click()
    expect(other.locator(".call-action").first).to_have_text("Go to the call")
    other.locator(".call-action").first.click()
    expect(page.locator(room)).to_be_visible()
    assert_live(page)
    assert len(posts) == 1
    open_nav(page, "settings")
    mark.locator(".call-mark-end").click()
    assert_ended(page)
    expect(mark).to_be_hidden()
    assert page.locator("html").get_attribute("data-place-open") == "settings", "End ends the call alone"
    close_place(page)
    expect(page.locator(room)).to_be_visible()
    assert retained.evaluate("el => el.isConnected"), "ending the call keeps the same room"
    assert not subscription_ui["errors"]


@pytest.mark.parametrize("width", [360, 1280])
def test_composer_inserted_text_restores_send(subscription_ui, monkeypatch, width):
    from playwright.sync_api import expect
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=width, scheme="light")
    talk = page.locator("#page-chat [data-call-entry='talk']")
    talk.wait_for()
    page.locator("#page-chat [data-composer-plus]").click()
    page.get_by_role("menuitem", name="Make a button…").click()
    expect(page.locator("#chat-input")).not_to_have_value("")
    expect(page.locator("#page-chat .chat-send-inline")).to_have_text("Send")
    assert not posts
    page.locator("#chat-input").fill("")
    expect(talk).to_be_visible()


def open_calls_settings(page):
    """The Calls skill's own page of Settings, over Skills: the form it registered (settings_extension_forms.js)."""
    page.wait_for_function("() => Boolean(window.__ouroSettings)")
    assert page.evaluate("() => window.__ouroSettings.open('skill/live_conversation')") is not False


def navigate(page, name):
    """A place by its icon; `chat` is the room under it again, by the window's own ×."""
    close_place(page) if name == 'chat' else open_nav(page, name)


def _call_locale(page):
    missing = []

    def collect(route):
        missing.extend(route.request.post_data_json['items'])
        route.fulfill(json={'accepted': 0, 'dropped': 0})

    page.route('**/api/ui/i18n/missing', collect)

    def change(tag, entries=None):
        page.evaluate("""async value => {
            const i18n = await import('/static/modules/i18n.js');
            await i18n.pendingBootRead();
            i18n.setLanguage(value.language, value);
            await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        }""", {'language': tag, 'english': tag == 'en',
                'entries': {key: {'text': value, 'provenance': 'owner'} for key, value in (entries or {}).items()}})

    def posted():
        page.evaluate("""async () => {
            const { pendingMisses, flushMisses } = await import('/static/modules/i18n.js');
            for (let i=0; i<16 && pendingMisses().length; i++) await flushMisses();
        }""")
        return missing

    return change, posted


def _missing_model_fixture():
    # The catalog and both real POST producers are checked against these same bodies by the Python tests.
    return json.loads((ROOT / 'web/tests/fixtures/model_unavailable_refusal.json').read_text(encoding='utf-8'))


def test_stale_talk_offer_says_the_missing_model_as_a_literal(subscription_ui, monkeypatch):
    from playwright.sync_api import expect

    page, posts = open_call_ui(subscription_ui, monkeypatch, width=360, scheme='dark')
    change, posted = _call_locale(page)
    answer = _missing_model_fixture()['talk']

    def refuse(route):
        posts.append(route.request.post_data_json)
        route.fulfill(status=answer['status'], json=answer['body'])

    page.route('**/api/call/open', refuse)
    key = answer['body']['notice']['template']
    value = answer['body']['notice']['values']['model']
    state = page.locator('#page-chat .call-state')
    change('de')
    page.locator('#page-chat [data-call-entry="talk"]').click()
    expect(state).to_have_text(answer['body']['error'])
    assert any(item['key'] == key and item['context'].get('params') == ['model'] for item in posted())
    assert page.evaluate('''() => {
        const f = __callFixture;
        return f.sockets.length === 0 && f.microphones === 1 && f.tracks.length > 0
            && f.tracks.every(track => track.readyState === 'ended');
    }'''), 'the refused call released its capture before language changes'
    counters = '[__callFixture.sockets.length, __callFixture.microphones, __callFixture.stopped]'
    before = page.evaluate(counters)
    ru = 'В каталоге движка нет модели {model}'
    for tag in ('ru', 'en', 'ru'):
        change(tag, {key: ru} if tag == 'ru' else {})
        words = ru.format(model=value) if tag == 'ru' else answer['body']['error']
        expect(state).to_have_text(words)
        expect(state).to_have_attribute('title', words)
    # The refusal keeps the step it always had: Try again, which only the owner's press runs. The locale changes above
    # started nothing; the press starts exactly one more admission, a fresh synthetic POST.
    retry = page.locator('#page-chat .call-action:visible')
    expect(retry).to_have_text('Try again')
    assert len(posts) == 1
    assert page.evaluate(counters) == before
    retry.click()
    expect(state).to_have_text(ru.format(model=value))
    assert len(posts) == 2
    assert value.strip("'") not in json.dumps(posted())
    browser.capture(page, 'call-admission-refusal-localized-360')


@pytest.mark.parametrize('width,scheme', [(360, 'dark'), (1280, 'light')])
def test_open_call_changes_language_without_restart(subscription_ui, tmp_path, monkeypatch, width, scheme):
    from playwright.sync_api import expect

    from ouroboros import dialogue_store
    from supervisor.message_ingress import _chat_record
    from tests._room_browser_shared import recording_chat_bridge, serve_chat_history

    vision = width == 360
    page = subscription_ui['page']
    sockets = []

    def connect(socket):
        sockets.append(socket)
        socket.send(browser.PROFILE_FRAME)
        socket.send(json.dumps({'type': 'heartbeat'}))

    page.route_web_socket('**/ws', connect)
    bridge, frames = recording_chat_bridge(tmp_path, monkeypatch)
    page, posts = open_call_ui(subscription_ui, monkeypatch, width=width, scheme=scheme, engine='gemini' if vision else 'grok')
    change, posted = _call_locale(page)
    page.wait_for_function('scope => window.__ouroWs?.servingProfileScope() === scope', arg=browser.PREVIEW_SCOPE)
    engine, model = 'CallZebra engine', 'CallZebra model {engine} $&'
    opening_fact = {'engine': engine, 'model': model, 'vision': vision}
    sense = 'sees the shared screen' if vision else 'no screen vision'
    label = f'{engine}, {model}; {sense}'
    opening = f'The owner has just opened this call and can hear you now. Engine: {label}.'
    opening_id = f'call:{CALL_ID}:open'
    row = page.locator(f'#page-chat [data-client-message-id="{opening_id}"]')
    line = page.locator('#page-chat .call-card-engine')

    def admit_after_echo(route):
        posts.append(route.request.post_data_json)
        bridge.ui_send(opening, client_message_id=opening_id, task_metadata={'host_fact': {
            'kind': 'call_open', 'call_id': CALL_ID, **opening_fact,
        }})
        [frame] = frames
        assert frame['call_engine'] == opening_fact
        assert frame['row_client_message_id'] == opening_id
        sockets[-1].send(json.dumps(frame))
        expect(row).to_have_attribute('data-system-type', 'call_open')
        expect(line).to_have_text(label)
        expect(line).to_be_hidden()  # folded before this page knows the ID; the test emits no caption yet
        route.fulfill(json={'call_id': CALL_ID, 'ws_path': f'/ws/call/{CALL_ID}', 'vision': vision})

    page.route('**/api/call/open', admit_after_echo)
    start_call(page)
    expect(line).to_be_visible()
    expect(line).to_have_text(label)
    line.evaluate('node => { node.testSameEngine = true; }')
    page.evaluate("""() => {
        const socket = __callFixture.sockets[0];
        socket.emit({type:'caption',speaker:'owner',text:'CallZebra spoken sample',final:true,item_id:'synthetic'});
        socket.emit({type:'activity',activity:'working',label:'Searching CallZebra tool'});
    }""")
    state = page.locator('#page-chat .call-state')
    sub = page.locator('#page-chat .call-sub')
    expect(state).to_have_text('Working')
    page.locator('#page-chat .call-keyboard').click()
    draft = page.locator('#page-chat #chat-input')
    draft.fill('CallZebra unsent draft')
    draft.focus()
    state.evaluate('node => { node.testSameState = true; }')
    change('de')
    offered = posted()
    assert any(item['key'] == 'Working' for item in offered), offered
    assert 'CallZebra' not in json.dumps(offered)
    statement = ("The call could not start on {engine}: the engine accepted the call's setup, then refused its input "
                 'before its first answer.')
    refusal = 'Движок {engine} принял настройки звонка, затем отказался от ввода.'
    button = page.locator('#page-chat .call-action:visible')
    translated = 'видит общий экран' if vision else 'не видит экран'
    ru = {'Working': 'Работаю', statement: refusal, 'Open Calls': 'Открыть настройки звонков',
          f'{{engine}}, {{model}}; {sense}': f'{{engine}}, {{model}}; {translated}'}
    for tag in ('ru', 'en', 'ru'):
        change(tag, ru if tag == 'ru' else {})
        words = 'Работаю' if tag == 'ru' else 'Working'
        expect(state).to_have_text(words)
        expect(state).to_have_attribute('title', words)
        expect(sub).to_have_text('Searching CallZebra tool')
        expect(draft).to_be_focused()
        expect(draft).to_have_value('CallZebra unsent draft')
        assert state.evaluate('node => node.testSameState === true')
        expect(line).to_have_text(f'{engine}, {model}; {translated}' if tag == 'ru' else label)
        assert line.evaluate('node => node.testSameEngine === true')
        assert row.locator('.message').text_content() == opening
        assert_live(page)
    assert len(posts) == 1
    assert page.evaluate("[__callFixture.sockets.length, __callFixture.microphones, __callFixture.sent.filter(x => x.type === 'hello').length]") == [1, 1, 1]
    browser.capture(page, f'call-active-localized-{width}')
    english = statement.format(engine=engine)
    page.evaluate('frame => __callFixture.sockets[0].emit(frame)', {'type': 'state', 'state': 'closed',
        'reason': 'input_refused', 'detail': english, 'action': 'settings',
        'notice': {'code': 'input_refused', 'template': statement, 'values': {'engine': engine}}})
    for tag in ('ru', 'en', 'ru'):
        change(tag, ru if tag == 'ru' else {})
        words = refusal.format(engine=engine) if tag == 'ru' else english
        expect(state).to_have_text(words)
        expect(state).to_have_attribute('title', words)
        expect(button).to_have_text('Открыть настройки звонков' if tag == 'ru' else 'Open Calls')
    assert len(posts) == 1 and page.evaluate('__callFixture.sockets.length') == 1
    assert 'CallZebra' not in json.dumps(posted())
    browser.capture(page, f'call-refused-localized-{width}')

    # An ended call has a durable line; the same opening and its unlocalized names are restored by the real reader.
    _, spoken = _chat_record('in', 1, 0, 'A saved spoken line.', client_message_id=f'call:{CALL_ID}:item1',
                            task_id='spoken-call-fixture', drive_root=tmp_path, message_meta={'role': 'user'})
    dialogue_store.append(tmp_path, 'chat', spoken)
    serve_chat_history(page, tmp_path, browser.PREVIEW_SCOPE)
    with page.expect_response(lambda response: '/api/chat/history' in response.url) as loaded:
        page.reload()
    [saved] = [item for item in loaded.value.json()['messages'] if item.get('client_message_id') == opening_id]
    assert saved['call_engine'] == opening_fact and saved['text'] == opening
    assert saved['row_address'] == frames[0]['row_address']
    change('ru', ru)
    expect(line).to_have_text(f'{engine}, {model}; {translated}')
    expect(row.locator('.message')).to_have_text(opening)
    assert len(posts) == 1 and page.evaluate('__callFixture.sockets.length') == 0


def test_device_test_and_busy_reason_survive_a_language_change(subscription_ui, monkeypatch):
    from playwright.sync_api import expect

    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme='light', engine='gemini')
    open_calls_settings(page)
    change, posted = _call_locale(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    mic = form.locator('[data-call-device="mic"]')
    button = form.locator('[data-call-test="mic"]')
    meter = form.locator('[data-call-meter]')
    status = form.locator('[data-call-device-status]')
    expect(mic.locator('option')).to_have_count(2)
    mic.select_option('test-mic')
    change('de')
    page.evaluate("""async () => {
        const {acquire} = await import('/static/modules/media_capture.js');
        window.heldMic = acquire({kind:'audio',owner:{},label:'CallZebra hardware {label} $&',capture:false});
        if (heldMic.code) throw new Error('synthetic microphone not reserved');
    }""")
    button.click()
    expect(status).to_have_text('The microphone is in use by CallZebra hardware {label} $&.')
    offered = posted()
    assert any(item['key'] == 'The microphone is in use by {label}.' for item in offered), offered
    assert 'CallZebra' not in json.dumps(offered)
    ru = {'The microphone is in use by {label}.': 'Микрофон занят: {label}.',
          'Stop the test': 'Остановить проверку', 'System default': 'Системное устройство',
          'Speak: the meter follows your microphone.': 'Говори: индикатор показывает сигнал микрофона.'}
    change('ru', ru)
    expect(status).to_have_text('Микрофон занят: CallZebra hardware {label} $&.')
    page.evaluate('heldMic.release()')
    button.click()
    expect(meter).to_be_visible()
    expect(status).to_have_text(ru['Speak: the meter follows your microphone.'])
    counters = '[__callFixture.microphones,__callFixture.stopped,__callFixture.contexts.length,__callFixture.enumerations]'
    before = page.evaluate(counters)
    reads = list(subscription_ui['call_reads'])
    for tag in ('en', 'ru'):
        change(tag, ru if tag == 'ru' else {})
        expect(button).to_have_text('Остановить проверку' if tag == 'ru' else 'Stop the test')
        expect(meter).to_be_visible()
        expect(mic).to_have_value('test-mic')
        expect(mic.locator('option[value="test-mic"]')).to_have_text('Synthetic microphone')
        expect(mic.locator('option[value=""]')).to_have_text('Системное устройство' if tag == 'ru' else 'System default')
        assert page.evaluate(counters) == before
    assert subscription_ui['call_reads'] == reads and 'CallZebra' not in json.dumps(posted())
    browser.capture(page, 'device-test-localized')
    button.click()
    expect(meter).to_be_hidden()


def _check_failed_call_save(ui, page, form):
    from playwright.sync_api import expect

    missing = []

    def read_miss(route):
        missing.append(route.request.post_data_json)
        route.fulfill(json={"ok": True})

    page.route('**/api/ui/i18n/missing', read_miss)
    language = """async value => (await import('/static/modules/i18n.js')).setLanguage(value.language, value)"""
    page.evaluate(language, {"language": "de", "english": False, "revision": 110, "entries": {}})
    page.evaluate("window.__settingsSignals=[]; window.addEventListener('ouro:settings-updated', e => __settingsSignals.push(e.detail))")
    reason = 'Unknown model CALL_PRIVATE_MARIGOLD.'
    ui['call_save_error'] = reason
    saves = len(ui['call_saves'])
    toggle = form.locator('[name="enabled"]')
    toggle.uncheck()  # the real form auto-saves on change
    result = form.locator('[data-extension-settings-status]')
    expect(result).to_contain_text(reason)
    assert len(ui['call_saves']) == saves + 1
    toggle.focus()
    reads = list(ui['call_reads'])
    page.evaluate("""async () => {
        const {pendingMisses, flushMisses} = await import('/static/modules/i18n.js');
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        while (pendingMisses().length) await flushMisses();
    }""")
    assert any(item['key'].startswith('Details') for batch in missing for item in batch['items']), missing
    assert 'CALL_PRIVATE_MARIGOLD' not in json.dumps(missing, ensure_ascii=False)
    details = result.locator('summary')
    for revision, tag in enumerate(('ru', 'en', 'ru', 'en'), 111):
        entries = {"Details": {"text": "Подробности о сохранении"}} if tag == 'ru' else {}
        page.evaluate(language, {"language": tag, "english": tag == 'en', "revision": revision, "entries": entries})
        expect(details).to_have_text("Подробности о сохранении" if tag == 'ru' else 'Details')
        expect(result.locator('[data-i18n-authored]')).to_have_text(reason)
        expect(result.locator('pre')).to_contain_text('CALL_PRIVATE_MARIGOLD')
        expect(form.locator('[name="instructions"]')).to_have_value('Speak briefly in this synthetic call.')
        expect(toggle).not_to_be_checked()
        expect(toggle).to_be_focused()
    assert ui['call_reads'] == reads and page.evaluate('__settingsSignals.length') == 0
    ui['call_save_error'] = False


def test_calls_over_limit_autosave_keeps_draft_while_localizing_host_refusal(subscription_ui, monkeypatch, tmp_path):
    from playwright.sync_api import expect

    page, posts = open_call_ui(subscription_ui, monkeypatch, width=390, scheme='light', config_state_dir=tmp_path)
    open_calls_settings(page)
    change, posted = _call_locale(page)
    change('de')
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    instructions = form.locator('[name="instructions"]')
    marker = 'PrivateWren draft '
    draft = marker.ljust(8001, 'x')
    english = 'instructions must be text up to 8000 characters'
    message = 'В инструкциях к звонку должно быть не больше 8000 знаков.'
    with page.expect_response(lambda reply: reply.request.method == 'POST'
                              and reply.url.endswith('/live_conversation/config')) as refused:
        instructions.fill(draft)
        instructions.press('Tab')
    assert refused.value.status == 400
    body = refused.value.json()
    assert body == {'ok': False, 'error': f'configuration: {english}',
                    'notice': {'code': 'call_instructions_invalid', 'template': english, 'values': {}}}
    assert subscription_ui['call_saves'][-1]['instructions'] == draft
    assert not (tmp_path / 'conversation.json').exists()

    result = form.locator('[data-extension-settings-status]')
    expect(result).to_contain_text(english)
    instructions.focus()
    counters = '() => [__callFixture.microphones, __callFixture.enumerations, __callFixture.sockets.length]'
    before = (list(subscription_ui['call_reads']), len(subscription_ui['call_saves']), page.evaluate(counters))
    for locale in ('ru', 'en', 'ru'):
        change(locale, {english: message, 'Details': 'Подробности'} if locale == 'ru' else {})
        expect(result).to_contain_text(message if locale == 'ru' else english)
        expect(result.locator('summary')).to_have_text('Подробности' if locale == 'ru' else 'Details')
        expect(result.locator('pre')).to_contain_text(english)
        assert instructions.input_value() == draft
        expect(instructions).to_be_focused()
    assert (subscription_ui['call_reads'], len(subscription_ui['call_saves']), page.evaluate(counters)) == before
    assert not posts and marker not in json.dumps(posted(), ensure_ascii=False)
    result.scroll_into_view_if_needed()
    browser.capture(page, 'call-instruction-limit-localized')


@pytest.mark.parametrize('width', [360, 1280])
def test_catalog_settings_save_and_client_devices(subscription_ui, monkeypatch, width):
    from playwright.sync_api import expect
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=width, scheme='light', engine='gemini')
    open_calls_settings(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    catalogs = subscription_ui['call_config']['catalogs']
    setup_help = page.locator('#extension-settings-sections .settings-extension-components > .settings-section-copy')
    expect(setup_help).to_contain_text('Russia or Belarus')  # General disclosure, independent of the selected engine's help.
    by_id = {catalog['id']: catalog for catalog in catalogs}
    expect(form.locator('[name="provider"] option')).to_have_count(len(catalogs))
    assert form.locator('[name="provider"] option').evaluate_all('(nodes) => nodes.map(n => n.value)') == list(by_id)
    expect(form.locator('.settings-extension-actions > button[type="submit"]')).to_be_enabled()

    def assert_catalog_model(catalog, model):
        assert form.locator('[name="model"] option').evaluate_all('(nodes) => nodes.map(n => n.value)') == [
            '', *[item['id'] for item in catalog['models']]]
        assert form.locator('[name="voice"] option').evaluate_all('(nodes) => nodes.map(n => n.value)') == [
            '', *[voice['id'] for voice in model['voices']]]
        for knob in ('pause', 'interruptions', 'thinking', 'search'):
            expect(form.locator(f'[name="{knob}"]')).to_have_count(int(knob in model['honours']))
            note = dict(model['notes']).get(knob)
            if note:
                expect(form.locator(f'[data-call-knob-note="{knob}"]')).to_have_text(note)
        expect(form.locator('[name="provider"] + .ui-field-help')).to_contain_text(catalog['privacy'])
        expect(form.locator('[data-call-memory]')).to_contain_text(f"{model['facts']['conversation_window_tokens']:,}")
        expect(form.locator('[data-call-memory]')).to_contain_text(model['facts']['source'])
        if model['facts']['basis'] == 'estimator':
            expect(form.locator('[data-call-memory]')).to_contain_text('tokens by Ouroboros’s own estimate')
        else:
            expect(form.locator('[data-call-memory]')).to_contain_text('provider tokens')

    gemini = by_id['gemini_live:gemini']
    assert_catalog_model(gemini, next(model for model in gemini['models'] if model['default']))
    expect(form).to_contain_text('Google does not offer Gemini Live in Russia or Belarus.')
    thinking = next(model for model in gemini['models'] if 'thinking' in model['honours'])
    form.locator('[name="model"]').select_option(thinking['id'])
    assert_catalog_model(gemini, thinking)
    expect(form.locator('[name="thinking"]')).to_have_value('')  # a newly chosen model starts at its own default
    expect(form.locator('[name="thinking"] option[value=""]')).to_have_text(
        f"Default ({thinking['thinking_default'] or thinking['thinking_levels'][0]})")
    form.locator('[name="thinking"]').select_option(thinking['thinking_levels'][-1])
    grok = by_id['grok_realtime:grok']
    form.locator('[name="provider"]').select_option(grok['id'])
    grok_model = next(model for model in grok['models'] if model['default'])
    assert_catalog_model(grok, grok_model)
    # Another engine starts at its own default, not at the level chosen for the last one, and names it (owner 28.10).
    expect(form.locator('[name="thinking"]')).to_have_value('')
    expect(form.locator('[name="thinking"] option[value=""]')).to_have_text(
        f"Default ({grok_model['thinking_default'] or grok_model['thinking_levels'][0]})")
    expect(form).not_to_contain_text('Google does not offer Gemini Live in Russia or Belarus.')
    form.locator('[name="provider"]').select_option('openai_realtime:openai')
    openai = by_id['openai_realtime:openai']  # its window is measured now (516830f85): the panel reads the catalogue's own facts
    assert_catalog_model(openai, next(model for model in openai['models'] if model['default']))
    form.locator('[name="instructions"]').fill('Speak briefly in this synthetic call.')
    form.locator('[data-call-device="mic"]').select_option('test-mic')
    form.locator('[data-call-processing="echoCancellation"]').uncheck()
    assert page.evaluate("JSON.parse(localStorage.getItem('ouroboros.call.devices')).mic") == 'test-mic'
    form.locator('[data-call-test="mic"]').click()
    expect(form.locator('[data-call-meter]')).to_be_visible()
    form.locator('[data-call-test="mic"]').click()
    expect(form.locator('[data-call-meter]')).to_be_hidden()
    form.locator('[data-call-test="camera"]').click()
    expect(form.locator('[data-call-camera-preview]')).to_be_visible()
    form.locator('[data-call-test="camera"]').click()
    form.locator('[data-call-test="speaker"]').click()
    expect(form.locator('[data-call-device-status]')).to_contain_text('soft note')
    browser.capture(page, f'call-settings-{width}')
    voice.no_page_scroll(page)
    # Call settings save themselves as they change; the page's Save Settings never reaches this form.
    form.locator('[name="provider"]').focus()   # leaving the instructions box commits them
    for _ in range(100):
        if (subscription_ui['call_saves']
                and subscription_ui['call_saves'][-1].get('instructions') == 'Speak briefly in this synthetic call.'):
            break
        page.wait_for_timeout(50)
    assert subscription_ui['call_saves'][-1]['provider'] == 'openai_realtime:openai'
    assert subscription_ui['call_saves'][-1]['instructions'] == 'Speak briefly in this synthetic call.'
    expect(form.locator('[data-extension-settings-status]')).not_to_contain_text('Saving')
    _check_failed_call_save(subscription_ui, page, form)
    form.locator('button[type="submit"]').click()   # the form's own Save still works
    page.wait_for_function('__settingsSignals.length === 1')
    assert subscription_ui['call_saves'][-1]['instructions'] == 'Speak briefly in this synthetic call.'
    assert not any('device' in key or key == 'echoCancellation' for key in subscription_ui['call_saves'][-1])
    # Closing the window ends a device test at once, one still waiting for its permission too, and keeps the form.
    # Choosing another page explicitly removes the old form; another skill's mount signal and a fresh Calls form must
    # still bind the device controls and autosave once.
    form.locator('[data-call-processing="echoCancellation"]').check()
    form.locator('[data-call-test="mic"]').click()
    expect(form.locator('[data-call-meter]')).to_be_visible()
    page.evaluate("""() => { const media = navigator.mediaDevices, ask = media.getUserMedia.bind(media);
        window.__letDevice = null;
        media.getUserMedia = async (wanted) => { if (window.__holdDevice) await new Promise((go) => { window.__letDevice = go; }); return ask(wanted); }; }""")
    ended = "() => __callFixture.tracks.length > 0 && __callFixture.tracks.every((track) => track.readyState === 'ended')"
    page.locator('.place-close').click()
    assert page.evaluate(ended), 'the test ended at the closing press'
    close_place(page)
    open_calls_settings(page)
    form.locator('[data-call-test="mic"]').wait_for(state='visible')
    page.wait_for_function("() => document.querySelector('#content[data-still]')")
    page.evaluate("window.__holdDevice = true")
    form.locator('[data-call-test="mic"]').click()
    page.wait_for_function("() => window.__letDevice")
    page.locator('.place-close').click()
    page.evaluate("() => { window.__holdDevice = false; window.__letDevice(); }")
    close_place(page)
    page.wait_for_timeout(300)
    assert page.evaluate(ended), 'a permission that came late started nothing'
    page.evaluate("window.__ouroSettings.open('tools', {map: true})")
    expect(page.locator('#page-settings [data-settings-page="skill/live_conversation"]')).to_have_count(0)
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:extension-settings-mounted'))")
    open_calls_settings(page)
    expect(form.locator('[data-call-device="mic"]')).to_have_count(1)
    expect(form.locator('[data-call-device="mic"]')).to_have_value('test-mic')
    saves = len(subscription_ui['call_saves'])
    form.locator('[name="provider"]').select_option(grok['id'])
    for _ in range(100):
        if len(subscription_ui['call_saves']) > saves and subscription_ui['call_saves'][-1].get('provider') == grok['id']:
            break
        page.wait_for_timeout(50)
    assert subscription_ui['call_saves'][-1]['provider'] == grok['id'], 'the form saves itself again'
    navigate(page, 'chat')
    assert page.locator("[data-call-entry='talk']").count() == 0
    assert not subscription_ui['errors']


def test_calls_settings_names_the_openai_credential_source_and_clears_it_for_a_usable_engine(subscription_ui, monkeypatch):
    """The Calls page tells the owner why the direct OpenAI engine cannot use its key and how to
    split the connections; an engine that is usable again carries no warning. The real Settings DOM
    and the real Calls page module; synthetic settings only, no call, no provider, no key."""
    from playwright.sync_api import expect
    from ouroboros.contracts.realtime import CatalogModel, ProviderCatalog
    from ouroboros.realtime_credentials import credential_source_issue
    from skills.live_conversation.plugin import model_json
    from skills.openai_realtime.plugin import CATALOG as OPENAI_CATALOG

    # The OpenAI key serves a compatible server, so the direct OpenAI engine cannot have it.
    # The wording is the product's own, not a copy of it.
    issue = credential_source_issue(OPENAI_CATALOG.credential_settings,
                                    {'OPENAI_BASE_URL': 'synthetic-compatible-source'})
    assert issue['code'] == 'credential_source'
    page, calls = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme='light', engine='openai')
    # The source fact belongs to the OpenAI engine; the other engines stay usable.
    for row in subscription_ui['call_config']['catalogs']:
        row['credential_issue'] = issue if row['id'] == 'openai_realtime:openai' else None
    legacy = ProviderCatalog('Legacy audio relay', (CatalogModel('audio', 'Audio', default=True),
                                                    CatalogModel('vision', 'With images', vision=True)), ('TEST_KEY',))
    subscription_ui['call_config']['catalogs'].append({'id': 'legacy:voice', 'label': legacy.label,
        'models': [model_json(model) for model in legacy.models]})  # older projection can omit privacy entirely
    open_calls_settings(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    note = form.locator('[data-call-credential-note]')
    engine = form.locator('[name="provider"]')
    help_text = form.locator('[name="provider"] + .ui-field-help')
    expect(engine).to_have_value('openai_realtime:openai')
    expect(note).to_be_visible()
    expect(note).to_contain_text('The OpenAI key is assigned to a compatible server.')
    expect(note).to_contain_text('move the server to its own connection')
    expect(note).to_contain_text('set a direct OpenAI key in Accounts and keys')
    expect(help_text).to_have_text(OPENAI_CATALOG.privacy)
    expect(engine).to_have_accessible_description(f'{OPENAI_CATALOG.privacy} {note.inner_text()}')
    browser.capture(page, 'call-settings-openai-credential-source')
    # The note is a live region: it must stay mounted while its content is updated, or a screen
    # reader loses the very warning it exists to speak. Watch every removal in the form for the
    # mounted node itself or an ancestor of it.
    page.evaluate("""() => {
        const note = document.querySelector('[data-extension-settings-form][data-skill="live_conversation"] [data-call-credential-note]');
        window.__callNote = note;
        window.__callNoteRemovals = [];
        window.__callNoteObserver = new MutationObserver(records => {
            for (const record of records) for (const node of record.removedNodes)
                if (node === note || node.contains(note)) window.__callNoteRemovals.push('note or an ancestor');
        });
        window.__callNoteObserver.observe(note.closest('form'), {childList: true, subtree: true});
    }""")

    def note_stays_mounted():
        assert page.evaluate(
            "() => document.querySelector('[data-extension-settings-form][data-skill=\"live_conversation\"] [data-call-credential-note]') === window.__callNote"
        ), 'the mounted note node stays in the document'
        assert page.evaluate("() => window.__callNoteRemovals") == [], 'the note (or an ancestor) was removed from the document'

    words = form.locator('[name="instructions"]')
    words.fill('A draft for the next call.')
    config = subscription_ui['call_config']
    config['provider'] = 'grok_realtime:grok'
    selected = next(row for row in config['catalogs'] if row['id'] == 'openai_realtime:openai')
    selected['credential_issue'] = {**issue, 'detail': 'Choose a call engine in Settings.'}
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(note).to_have_text(selected['credential_issue']['detail'])
    expect(engine).to_have_accessible_description(f'{OPENAI_CATALOG.privacy} {note.inner_text()}')
    expect(engine).to_have_value('openai_realtime:openai')
    expect(words).to_be_focused()
    expect(words).to_have_value('A draft for the next call.')
    assert not subscription_ui['call_saves']
    note_stays_mounted()  # the availability refresh updates the note in place

    selected['credential_issue'] = None
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(note).to_be_hidden()
    expect(engine).to_have_accessible_description(OPENAI_CATALOG.privacy)
    expect(words).to_be_focused()
    note_stays_mounted()
    browser.capture(page, 'call-settings-openai-credential-resolved')

    # Changing the choice keeps the same live region and now describes the new engine alone.
    engine.focus()
    engine.select_option('grok_realtime:grok')
    expect(engine).to_be_focused()
    expect(note).to_be_hidden()
    grok = next(row for row in config['catalogs'] if row['id'] == 'grok_realtime:grok')
    expect(engine).to_have_accessible_description(grok['privacy'])
    expect(words).to_have_value('A draft for the next call.')
    expect(note).to_have_text('')
    expect(form).not_to_contain_text('assigned to a compatible server')
    note_stays_mounted()  # an engine change repaints the section around the mounted note
    browser.capture(page, 'call-settings-grok-no-credential-warning')

    engine.select_option('legacy:voice')
    disclosure = ('Legacy audio relay receives call audio and the call’s context, including the Ouroboros memory '
                  'and room messages included in the call. The engine does not say where it processes this data.')
    expect(help_text).to_have_text(disclosure)
    expect(engine).to_have_accessible_description(disclosure)
    browser.capture(page, 'call-settings-legacy-audio')
    form.locator('[name="model"]').select_option('vision')
    disclosure = disclosure.replace('audio and', 'audio, the frames you show, and')
    expect(help_text).to_have_text(disclosure)
    expect(engine).to_have_accessible_description(disclosure)
    note_stays_mounted()
    browser.capture(page, 'call-settings-legacy-vision')
    assert not calls and page.evaluate('__callFixture.microphones === 0 && __callFixture.sockets.length === 0')


def test_leaving_calls_settings_stops_the_preview_and_keeps_the_draft(subscription_ui, monkeypatch):
    from playwright.sync_api import expect

    # open_call_ui supplies synthetic tracks and a local config route; no hardware or call is opened.
    page, calls = open_call_ui(subscription_ui, monkeypatch, width=1360, scheme='light')
    rail = page.locator('#page-settings [data-settings-open="appearance"]')  # another row of the list beside the form
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    words = form.locator('[name="instructions"]')
    subscription_ui['call_read_error'] = True
    open_calls_settings(page)
    expect(words).to_be_disabled()
    expect(form.locator('button[type="submit"]')).to_be_disabled()
    rail.click()
    expect(form).to_have_count(0)
    subscription_ui['call_read_error'] = False
    open_calls_settings(page)
    expect(form.locator('[data-call-device="mic"]')).to_be_visible()
    subscription_ui['call_save_error'] = 'Synthetic save failed'
    words.fill('Keep this draft when I change pages.')
    form.locator('[name="provider"]').focus()
    expect(form.locator('[data-extension-settings-status]')).to_contain_text('Synthetic save failed')
    form.locator('[data-call-test="mic"]').click()
    expect(form.locator('[data-call-meter]')).to_be_visible()
    track = page.evaluate_handle('() => window.__callFixture.tracks.at(-1)')
    assert track.evaluate('t => t.readyState') == 'live'
    rail.click()
    expect(form).to_have_count(0, timeout=3000)
    assert track.evaluate('t => t.readyState') == 'ended', 'leaving the level releases its own preview now'
    open_calls_settings(page)
    expect(words).to_have_value('Keep this draft when I change pages.')
    expect(form.locator('[data-call-meter]')).to_be_hidden()
    assert calls == []
    page.close()


@pytest.mark.parametrize('start_width,end_width', [(390, 1087), (1440, 390)])
def test_retained_calls_form_keeps_autosave_and_devices_after_another_skill_mount(subscription_ui, monkeypatch, start_width, end_width):
    from playwright.sync_api import expect
    from tests.settings_browser_helpers import settings_page
    from tests.settings_section_helpers import header_back

    page, _ = open_call_ui(subscription_ui, monkeypatch, width=start_width, scheme='light')
    open_calls_settings(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    expect(form.locator('[data-call-device="mic"]')).to_have_count(1)
    # A failed autosave keeps the existing typed words. It does not turn Calls into an explicit-Save form.
    answer = _missing_model_fixture()['settings']
    values = answer['body']['notice']['values']
    key = answer['body']['notice']['template']
    subscription_ui['call_save_error'] = answer
    change, posted = _call_locale(page)
    change('de')
    form.locator('[name="instructions"]').fill('Keep these words for my return.')
    form.locator('[name="provider"]').focus()
    result = form.locator('[data-extension-settings-status]')
    phrase = result.locator('[data-i18n-fmt]')
    expect(phrase).to_have_text(key.format(**values))
    expect(result.locator('pre')).to_have_text(answer['body']['error'])
    assert any(item['key'] == key for item in posted())
    ru = 'В каталоге движка нет модели {model}'
    change('ru', {'Details': 'Подробности отказа', 'Save': 'Сохранить', 'Microphone': 'Микрофон',
                  'System default': 'Устройство по умолчанию', key: ru})
    details = form.locator('[data-extension-settings-status] summary')
    save_button = form.locator('button[type="submit"]')
    expect(phrase).to_have_text(ru.format(**values))
    expect(details).to_have_text('Подробности отказа')
    expect(save_button).to_have_text('Сохранить')
    expect(form.get_by_text('Микрофон', exact=True)).to_be_visible()
    browser.capture(page, f'call-settings-refusal-localized-{start_width}')
    saves_before_back = len(subscription_ui['call_saves'])
    page.evaluate("window.__retainedCalls = document.querySelector('[data-extension-settings-form][data-skill=\"live_conversation\"]')")
    page.evaluate("window.__ouroSettings.open('accounts')")
    settings_page(page, 'accounts').wait_for(state='visible')
    page.evaluate("window.__ouroSettings.open('skill/without_settings')")
    expect(settings_page(page, 'skill/without_settings')).to_contain_text('No extension settings registered.')
    assert page.evaluate('!window.__retainedCalls.isConnected')
    change('en')
    page.set_viewport_size({'width': end_width, 'height': 844})
    page.locator('#page-settings [data-settings-home]').wait_for(state='visible' if end_width == 1087 else 'hidden')
    header_back(page).click()
    settings_page(page, 'accounts').wait_for(state='visible')
    header_back(page).click()
    expect(form).to_be_visible()
    assert form.evaluate('node => node === window.__retainedCalls'), 'Back retains the actual enhanced form'
    expect(form.locator('[name="instructions"]')).to_have_value('Keep these words for my return.')
    expect(form.locator('[data-call-device="mic"]')).to_have_count(1)
    expect(phrase).to_have_text(key.format(**values))
    expect(result.locator('pre')).to_have_text(answer['body']['error'])
    expect(details).to_have_text('Details')
    expect(save_button).to_have_text('Save')
    expect(form.get_by_text('Microphone', exact=True)).to_be_visible()
    expect(form.locator('[data-call-device="mic"] option[value=""]')).to_have_text('System default')
    assert len(subscription_ui['call_saves']) == saves_before_back
    assert _missing_model_fixture()['model'] not in json.dumps(posted())
    browser.capture(page, f'call-settings-return-from-{start_width}-to-{end_width}')
    # A word scoped to this page's own mic select cannot answer on a select kept outside the page: a language chosen
    # while the form is away is said there when Back shows the page, over the same generic word on the other selects.
    page.evaluate("window.__ouroSettings.open('accounts')")
    settings_page(page, 'accounts').wait_for(state='visible')
    page.evaluate("window.__ouroSettings.open('skill/without_settings')")
    expect(settings_page(page, 'skill/without_settings')).to_contain_text('No extension settings registered.')
    assert page.evaluate('!window.__retainedCalls.isConnected')
    change('ru', {'System default': 'Устройство по умолчанию',
                  'System default\x1f#page-settings [data-call-device="mic"]': 'Микрофон системы'})
    header_back(page).click()
    settings_page(page, 'accounts').wait_for(state='visible')
    header_back(page).click()
    expect(form).to_be_visible()
    assert form.evaluate('node => node === window.__retainedCalls'), 'Back retains the actual enhanced form'
    expect(form.locator('[data-call-device="mic"] option[value=""]')).to_have_text('Микрофон системы')
    expect(form.locator('[data-call-device="camera"] option[value=""]')).to_have_text('Устройство по умолчанию')
    assert len(subscription_ui['call_saves']) == saves_before_back
    form.locator('[data-call-device="mic"]').scroll_into_view_if_needed()
    browser.capture(page, f'call-scoped-options-after-back-{end_width}')
    change('en')
    subscription_ui['call_save_error'] = False
    saves = len(subscription_ui['call_saves'])
    form.locator('[name="instructions"]').fill('Save once after the return.')
    form.locator('[name="provider"]').focus()
    expect(form.locator('[data-extension-settings-status]')).to_contain_text('Saved')
    assert len(subscription_ui['call_saves']) == saves + 1
    assert subscription_ui['call_saves'][-1]['instructions'] == 'Save once after the return.'
    assert page.url.startswith(subscription_ui['url'])
    assert not subscription_ui['errors']
    page.close()


@pytest.mark.parametrize('provider', ['gemini_live:gemini', 'grok_realtime:grok'])
def test_settings_engine_switch_saves_through_config_and_survives_reload(subscription_ui, monkeypatch, tmp_path, provider):
    """Real Settings DOM and config persistence; media and credential availability are synthetic."""
    from playwright.sync_api import expect
    from skills.live_conversation import plugin
    from tests.test_live_conversation_config import API, request

    catalogs = [(f'{skill}:{name}', importlib.import_module(f'skills.{skill}.plugin').CATALOG)
                for skill, name in [('gemini_live', 'gemini'), ('grok_realtime', 'grok'), ('openai_realtime', 'openai')]]
    monkeypatch.setattr(plugin, 'registered_catalogs', lambda: catalogs)
    monkeypatch.setattr(plugin, 'call_offer', lambda config: {'offered': config.enabled})
    api = API(tmp_path)
    plugin.register(api)
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme='light', engine='openai')
    # Playwright's sync callbacks run on its event loop. The real async config
    # handler runs in this owned thread, writing only this test's state directory.
    with ThreadPoolExecutor(max_workers=1) as server:
        status, _ = server.submit(request, api, {'enabled': True, 'provider': 'openai_realtime:openai'}).result(timeout=5)
        assert status == 200

        def config_route(route):
            body = route.request.post_data_json if route.request.method == 'POST' else None
            status, value = server.submit(request, api, body).result(timeout=5)
            route.fulfill(status=status, content_type='application/json', body=json.dumps(value))

        page.route('**/api/extensions/live_conversation/config', config_route)
        open_calls_settings(page)
        form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
        choices = form.locator('[name="provider"]')
        save = form.locator('.settings-extension-actions > button[type="submit"]')
        expect(choices.locator('option')).to_have_count(len(catalogs))
        assert choices.locator('option').evaluate_all('(nodes) => nodes.map(n => n.value)') == [key for key, _ in catalogs]
        expect(choices).to_have_value('openai_realtime:openai')
        expect(save).to_be_enabled()
        choices.select_option(provider)
        with page.expect_response(lambda response: response.url.endswith('/live_conversation/config')
                                  and response.request.method == 'POST'
                                  and response.request.post_data_json.get('provider') == provider) as saved:
            save.click()
        assert saved.value.status == 200
        assert saved.value.json()['provider'] == provider
        assert json.loads((tmp_path / 'feature/conversation.json').read_text())['provider'] == provider
        assert api.feature['configure']().provider == provider
        page.reload()
        page.wait_for_selector('#chat-input')
        open_calls_settings(page)
        expect(choices).to_have_value(provider)
        expect(choices.locator('option')).to_have_count(len(catalogs))
        expect(save).to_be_enabled()
        assert not subscription_ui['errors']
        page.unroute('**/api/extensions/live_conversation/config', config_route)


def test_settings_device_change_reaches_live_call_without_stealing_its_capture(subscription_ui, monkeypatch):
    from playwright.sync_api import expect
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=1280, scheme='light', engine='gemini')
    start_call(page)
    open_calls_settings(page)
    form = page.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    form.locator('[data-call-device="mic"]').select_option('test-mic')
    page.wait_for_function('__callFixture.microphones === 2 && __callFixture.tracks[0].readyState === "ended"')
    assert page.evaluate('__callFixture.tracks[1].readyState') == 'live'
    assert page.evaluate('__callFixture.sockets.length === 1 && __callFixture.sockets[0].readyState === 1')
    form.locator('[data-call-device="speaker"]').select_option('test-speaker')
    page.wait_for_function('__callFixture.contexts[0].sinkId === "test-speaker"')
    form.locator('[data-call-test="mic"]').click()
    expect(form.locator('[data-call-device-status]')).to_contain_text('in use by Live Conversation')
    assert page.evaluate('__callFixture.microphones') == 2
    form.locator('[name="enabled"]').uncheck()
    form.locator('button[type="submit"]').click()
    assert_ended(page)
    assert not subscription_ui['errors']



def seed_refused_call(root, *, spoken=False):
    """A room after a call its context could not fit, stored as the host stores it: the call's opening row and the one
    System line the refusal leaves, its notice built by the real producer. A call that never spoke is path 1 (memory
    not measured); a ``spoken`` one is path 2, its open session's next connection, measured whole."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import row_address
    from ouroboros.realtime_setup import capacity_notice
    from supervisor.message_ingress import _chat_record

    call, task = "c" * 32, "t-refused"
    said = capacity_notice("Grok · xAI", {"basis": "estimator", "source": "the engine's catalogue",
                                          "observed": "2026-11-26"}, stage="session_renewal" if spoken else "task_preparation", need=93_857,
                           measured=spoken, reserve=12_000, window=80_000, model="grok-voice-3.0",
                           parts=() if spoken else (("marks", 37_935), ("constitution", 12_061), ("identity", 11_622)))
    _root, opening = _chat_record("in", 1, 0, "The owner opened this call. Engine: Grok · xAI, grok-voice-3.0; no screen vision.",
                                  ts="2026-11-26T09:00:00+00:00", client_message_id=f"call:{call}:open", task_id=task,
                                  drive_root=root, message_meta={"role": "system", "system_type": "call_open",
                                                                 "host_fact": {"kind": "call_open", "call_id": call}})
    dialogue_store.append(root, "chat", opening)
    if spoken:
        _root, word = _chat_record("in", 1, 0, "A synthetic owner word spoken on the call.",
                                   ts="2026-11-26T09:00:02+00:00", client_message_id=f"call:{call}:item1", task_id=task,
                                   drive_root=root, message_meta={"role": "user"})
        dialogue_store.append(root, "chat", word)
    _root, refusal = _chat_record("out", 1, 0, said["text"], ts="2026-11-26T09:00:05+00:00", task_id=task,
                                  drive_root=root, message_meta={"role": "system", "system_type": "", **said,
                                                                 "reply_to": {"address": row_address(opening)}})
    dialogue_store.append(root, "chat", refusal)
    return said


@pytest.mark.parametrize("code,reason,words", [
    pytest.param(1000, "call_closed", "The call ended; the room has the details", id="known-close"),
    pytest.param(1006, "", "The call ended unexpectedly", id="unexpected-loss"),
])
def test_call_close_offers_retry_only_for_connection_loss(
    subscription_ui, monkeypatch, record_property, code, reason, words,
):
    from playwright.sync_api import expect

    page, posts = open_call_ui(subscription_ui, monkeypatch, width=390, scheme="light")
    record_property("browser_engine", page.context.browser.browser_type.name)
    start_call(page)
    # Deliver the close on the fixture socket before any final state message.
    page.evaluate("""init => {
        const socket = window.__callFixture.sockets[0];
        socket.close();
        socket.onclose(new CloseEvent('close', init));
    }""", {"code": code, "reason": reason, "wasClean": code == 1000})
    sheet = page.locator("#page-chat .call-capsule")
    state = sheet.locator(".call-state")
    expect(state).to_be_visible()
    expect(state).to_have_text(words)
    expect(sheet.get_by_role("button", name="Close", exact=True)).to_be_visible()
    assert len(posts) == 1
    retry = sheet.get_by_role("button", name="Try again", exact=True)
    if reason == "call_closed":
        expect(retry).to_have_count(0)
        browser.capture(page, "call-known-close")
    else:
        expect(retry).to_be_visible()
        browser.capture(page, "call-unexpected-loss")
        retry.click()
        expect(state).to_have_text("Listening")
        assert len(posts) == 2


@pytest.mark.parametrize("width", [282, 581, 1280])
def test_a_call_that_could_not_start_shows_one_line_whose_details_open(
    subscription_ui, monkeypatch, tmp_path, width, record_property,
):
    """The room after a refused call reads as one System line, the folded call card, and the refusal's Details (stage,
    window, reserve, parts) open from that card: its own row, which carries them, is folded out of sight. The card's
    head is the refusal's phrase alone, in the body's weight (owner 27.10: one short system line with the reason);
    the next step reads under it, then Details, whose every line a reader scrolled to the end sees above the composer
    at the owner's working widths."""
    from playwright.sync_api import expect
    from ouroboros.host_notice import STEPS
    from tests._room_browser_shared import serve_chat_history

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    said = seed_refused_call(root)
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=width, scheme="light", engine="grok")
    record_property("browser_engine", page.context.browser.browser_type.name)
    # The history endpoint answers for the data profile this document proves, as the host does.
    serve_chat_history(page, root, page.evaluate(
        "document.querySelector('meta[name=\"ouroboros-chat-preview-scope\"]')?.content || ''"))
    page.reload()
    card = page.locator("#page-chat .call-card")
    expect(card).to_have_count(1)
    expect(card).to_have_attribute("data-call-card", "silent")
    title, step = card.locator(".call-card-title"), card.locator(".call-card-step")
    expect(title).to_have_text(said["text"])
    expect(step).to_have_text(STEPS["open_calls"])
    weights = page.evaluate("""() => [document.querySelector('#page-chat .call-card-title'), document.body]
        .map(node => Number(getComputedStyle(node).fontWeight))""")
    assert weights[0] == weights[1], weights
    below = lambda upper, lower: lower.bounding_box()["y"] >= upper.bounding_box()["y"] + upper.bounding_box()["height"] - 1
    assert below(title, step) and below(step, card.locator("details.ui-disclosure summary"))
    expect(page.locator("#page-chat .chat-bubble.system:visible")).to_have_count(0)
    browser.capture(page, f"refused-call-folded-{width}")
    details = card.locator("details.ui-disclosure")
    expect(details).to_have_count(1)
    expect(details.locator("pre")).to_be_hidden()
    details.locator("summary").click()
    shown = details.locator("pre")
    expect(shown).to_be_visible()
    for fact in ("80,000", "12,000", "marks 37,935", "at least 93,857", "grok-voice-3.0"):
        expect(shown).to_contain_text(fact)
    voice.no_page_scroll(page)
    page.evaluate("() => { const feed = document.querySelector('#chat-messages'); feed.scrollTop = feed.scrollHeight; }")
    hidden = page.evaluate("""() => {  // the Details' last line, at its left and right, is the topmost element there
        const pre = document.querySelector('#page-chat .call-card details.ui-disclosure pre');
        const box = pre.getBoundingClientRect(), y = box.bottom - 6;
        return [box.left + 8, box.right - 8].filter(x => !pre.contains(document.elementFromPoint(x, y)))
            .map(x => [x, y, document.elementFromPoint(x, y)?.className || 'outside the window']);
    }""")
    assert not hidden, hidden
    browser.capture(page, f"refused-call-details-{width}")
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()


@pytest.mark.parametrize("width", [390, 1280])
def test_a_call_that_spoke_then_ended_opens_its_notice_details(
    subscription_ui, monkeypatch, tmp_path, width, record_property,
):
    """A call that spoke one line and then ended for lack of room folds to an ended card. Opened, it reads the spoken
    line and how the call ended: the closing notice's one line (its phrase, then its step) with that notice's own
    Details (stage, window, reserve, model) under it, closed until the reader opens them. A rescan of the room keeps
    them open and single; a reload reads the same card again, folded."""
    from playwright.sync_api import expect
    from ouroboros.host_notice import STEPS
    from tests._room_browser_shared import serve_chat_history

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    said = seed_refused_call(root, spoken=True)
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=width, scheme="light", engine="grok")
    record_property("browser_engine", page.context.browser.browser_type.name)
    # The history endpoint answers for the data profile this document proves, as the host does, on every load.
    serve_chat_history(page, root, page.evaluate(
        "document.querySelector('meta[name=\"ouroboros-chat-preview-scope\"]')?.content || ''"))
    page.reload()
    card = page.locator("#page-chat .call-card")
    expect(card).to_have_count(1)
    expect(card).to_have_attribute("data-call-card", "ended")
    expect(card).to_have_attribute("data-call-open", "0")
    notice = card.locator(".call-line.notice")
    expect(notice).to_be_hidden()  # folded, the card is its head alone
    card.locator(".call-card-head").click()
    expect(card).to_have_attribute("data-call-open", "1")
    expect(card.locator(".call-line.owner")).to_have_count(1)
    spoken_line = card.locator(".call-line.owner .call-line-text")
    expect(spoken_line).to_be_visible()
    expect(spoken_line).to_have_text("A synthetic owner word spoken on the call.")
    expect(notice).to_have_count(1)
    expect(notice.locator(".call-line-text")).to_have_text(f"{said['text']} {STEPS['open_calls']}")
    expect(card.locator("details.ui-disclosure")).to_have_count(1)  # the notice's own, never also under the head
    details = notice.locator("details.ui-disclosure")
    shown = details.locator("pre")
    expect(shown).to_be_hidden()
    details.locator("summary").click()
    expect(shown).to_be_visible()
    for fact in ("next connection", "80,000", "12,000", "grok-voice-3.0"):
        expect(shown).to_contain_text(fact)
    summary = details.locator("summary")
    summary.focus()
    expect(summary).to_be_focused()
    browser.capture(page, f"ended-call-details-{width}")
    # A rescan, as any row arriving in the room starts: the room's last row is put back where it stands, and the card
    # folds its rows again into new lines. The reader's open Details stay open, once, under the new notice line.
    page.evaluate("""() => {
        document.querySelector('#page-chat .call-card .call-line.notice').dataset.scanned = 'before';
        const feed = document.querySelector('#chat-messages');
        feed.append(feed.lastElementChild);
    }""")
    expect(card.locator(".call-line.notice[data-scanned]")).to_have_count(0)
    expect(notice).to_have_count(1)
    expect(card.locator("details.ui-disclosure")).to_have_count(1)
    expect(details).to_have_attribute("open", "")
    expect(summary).to_be_focused()
    expect(shown).to_be_visible()
    page.reload()
    card = page.locator("#page-chat .call-card")
    expect(card).to_have_attribute("data-call-open", "0")
    card.locator(".call-card-head").click()
    expect(card.locator(".call-line.notice")).to_have_count(1)
    expect(card.locator("details.ui-disclosure")).to_have_count(1)
    expect(card.locator("details.ui-disclosure pre")).to_be_hidden()
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()


@pytest.mark.parametrize("width,scheme", [(390, "dark"), (1280, "light")])
def test_a_call_says_its_search_ran_again_on_standard_while_its_work_card_is_folded(
    subscription_ui, monkeypatch, tmp_path, width, scheme, record_property,
):
    """A finished call whose built-in web search was answered on a Standard retry: the call card folds the work card
    that carries the mark, so the call card says it, folded or opened. Without the stored fact it says nothing."""
    from playwright.sync_api import expect
    from ouroboros import dialogue_store
    from ouroboros.task_results import write_task_result
    from ouroboros.terminal_projection import mark_standard_retry
    from tests._room_browser_shared import serve_chat_history

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    seed_refused_call(root, spoken=True)
    # The search's own progress line is what keeps the call's work card in the room after a reload.
    dialogue_store.append(root, "progress", {"ts": "2026-11-26T09:00:03+00:00", "chat_id": 1, "task_id": "t-refused",
                                             "task_attempt": 0, "content": "🔍 Searching: a synthetic question"})
    write_task_result(root, "t-refused", "completed", chat_id=1, task_attempt=0, _is_direct_chat=True,
                      result="A synthetic call ending.")
    page, _ = open_call_ui(subscription_ui, monkeypatch, width=width, scheme=scheme, engine="grok")
    record_property("browser_engine", page.context.browser.browser_type.name)
    serve_chat_history(page, root, page.evaluate(
        "document.querySelector('meta[name=\"ouroboros-chat-preview-scope\"]')?.content || ''"))
    page.reload()
    card = page.locator("#page-chat .call-card")
    work = page.locator('#page-chat .chat-live-card[data-task-id="t-refused"]')
    expect(card).to_have_attribute("data-call-card", "ended")
    expect(work).to_have_count(1)
    expect(work).to_be_hidden()  # folded into the call
    retry = card.locator(".call-card-retry")
    expect(retry).to_be_hidden()
    mark_standard_retry(root, "t-refused", 0)
    page.reload()
    expect(work).to_have_attribute("data-standard-retry", "1")  # chat's own reading of the fact, on the folded card
    expect(work).to_be_hidden()
    expect(retry).to_be_visible()
    expect(retry).to_have_text("Web search retried on Standard")
    voice.no_page_scroll(page)
    browser.capture(page, f"call-search-retry-{width}-{scheme}")
    card.locator(".call-card-head").click()
    expect(card).to_have_attribute("data-call-open", "1")
    expect(retry).to_be_visible()
    browser.capture(page, f"call-search-retry-open-{width}-{scheme}")
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()
