"""Voice over the static SPA in a real engine (no runtime): no dictation mic until an engine is chosen; "+" → Add
dictation… → a fixture server engine → the mic; a recording with page-level fake media (the shared fixture takes no
launch flags, so getUserMedia answers an oscillator stream) → raw audio POSTed → words at the caret; a draft that
moved while transcribing gets the Insert/Copy offer; the engine menu turns dictation off. Read aloud runs the real
bundled Device voice module over a fake speechSynthesis: Stop on the reply being read, the voice menu's honest
destinations, the chosen voice used, Panic stopping it. 360 px and 1280 px, both themes, no horizontal scroll."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._phone_room_shared import VIEWPORT
from tests.test_design_system_gate_browser import rest, settle

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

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
], "progress": [], "profile_scope": setup_browser.PREVIEW_SCOPE}  # the profile the document proves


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


# Before a press that records: the page's microphone is the fixture's oscillator, held by navigator itself, and the
# engine's own capture refuses (FAKES), so the press cannot reach a real microphone.
NO_REAL_MICROPHONE = """() => {
    const media = navigator.mediaDevices;
    return Boolean(media) && Object.getOwnPropertyDescriptor(navigator, 'mediaDevices')?.value === media
        && Object.getPrototypeOf(media) === Object.prototype && String(media.getUserMedia).includes('createOscillator')
        && (!window.MediaDevices || MediaDevices.prototype.getUserMedia.name === 'nativeMicrophone'); }"""
# A recording's own first bytes by the type it was sent as (voice_recorder.js: MediaRecorder's WebM or MP4, or its WAV).
MAGIC = {"audio/webm": (0, bytes.fromhex("1a45dfa3")), "audio/mp4": (4, b"ftyp"), "audio/wav": (0, b"RIFF")}
SENT_AUDIO = """() => Promise.all(window.__sentAudio.map(async (audio) => ({
    type: audio.type, bytes: [...new Uint8Array(await audio.arrayBuffer())] })))"""


def sent_audio(page, state):
    """Each recording dictation sent, read where the page handed it to the network: a real container of the type it was
    sent as and, where the engine's driver shows a request's body (WebKit's shows none for a Blob), those bytes on the
    wire."""
    sent = page.evaluate(SENT_AUDIO)
    assert len(sent) == len(state["uploads"]), ("each upload kept where it was sent", len(sent), state["uploads"])
    wire = page.context.browser.browser_type.name != "webkit"
    for audio, (content_type, size, digest) in zip(sent, state["uploads"]):
        kind, body = content_type.split(";")[0].strip(), bytes(audio["bytes"])
        assert kind in MAGIC and audio["type"].split(";")[0].strip() == kind, (audio["type"], content_type)
        at, magic = MAGIC[kind]
        assert body[at:at + len(magic)] == magic, ("a recording, its container's own bytes", body[:12], content_type)
        if wire:
            assert (size, digest) == (len(body), hashlib.sha256(body).hexdigest()), ("those bytes on the wire", size)
    return sent


@pytest.mark.parametrize("width,scheme", [(360, "dark"), (1280, "light")])
def test_dictation_mic_appears_once_chosen_records_and_puts_words_at_the_caret(subscription_ui, width, scheme):
    state = {"whisper": True}
    page = open_app(subscription_ui, width=width, scheme=scheme, state=state)
    slot = page.locator("#page-chat [data-composer-voice]")
    field = page.locator("#page-chat #chat-input")
    page.wait_for_function("document.querySelector('#page-chat [data-composer-voice]') !== null")
    page.wait_for_timeout(300)
    assert slot.is_hidden() and slot.locator("button").count() == 0, "no dictation mic until an engine is chosen"
    # "+" → Add dictation… → the live engine, with where its audio goes.
    page.click("#page-chat #chat-plus")
    menu = page.locator(".chat-plus-menu:not([data-leaving])")
    menu.wait_for()
    items = [text.strip() for text in menu.locator("[role=menuitem]").all_inner_texts()]
    assert items[-2:] == ["Add dictation…", "Make a button…"], items
    menu.locator("[data-plus-item='dictation']").click()
    chooser = page.locator(".voice-chooser:not([data-leaving])")
    chooser.wait_for()
    option = chooser.locator("[data-voice-option='whisper-voice:stt']")
    assert option.locator(".voice-menu-line").inner_text() == "On this computer"
    box = chooser.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= width + 0.5, box
    setup_browser.capture(page, f"voice-chooser-{width}-{scheme}")
    option.click()
    mic = slot.locator(".voice-mic")
    mic.wait_for()
    assert state["prefs"][-1] == {"voice": {"stt": "whisper-voice:stt"}}
    size = mic.bounding_box()
    assert size["width"] >= 35.5 and size["height"] >= 35.5, size
    assert mic.get_attribute("aria-label") == "Dictate"
    no_page_scroll(page)
    setup_browser.capture(page, f"voice-mic-{width}-{scheme}")
    # Record → the face (time · Stop · Cancel) → Stop → raw audio to the engine → words at the caret.
    field.fill("Buy")
    assert page.evaluate(NO_REAL_MICROPHONE), "a press cannot reach a real microphone"
    mic.click()
    stop = slot.locator(".voice-stop:not([disabled])")
    stop.wait_for()
    assert slot.locator("[role=timer]").is_visible()
    assert page.evaluate("[window.__microphones, window.__nativeMicrophones]") == [1, 0], "the fixture's oscillator"
    no_page_scroll(page)
    setup_browser.capture(page, f"voice-recording-{width}-{scheme}")
    page.wait_for_timeout(700)
    stop.click()
    page.wait_for_function("document.querySelector('#page-chat #chat-input').value === 'Buy oat milk'")
    sent_audio(page, state)
    slot.locator(".voice-mic").wait_for()
    # The draft moves while the engine transcribes: the words wait in an offer; Insert puts them in.
    state.update(hold=True, words="and bread")
    assert page.evaluate(NO_REAL_MICROPHONE), "a press cannot reach a real microphone"
    slot.locator(".voice-mic").click()
    stop.wait_for()
    page.wait_for_timeout(500)
    stop.click()
    wait_until(lambda: state["held"], page)
    assert slot.locator(".voice-status").inner_text() == "Transcribing…"
    field.fill("Buy oat milk, eggs")
    state["held"].pop().fulfill(content_type="application/json", body=json.dumps({"text": "and bread"}))
    offer = page.locator("#page-chat .voice-offer")
    offer.wait_for()
    assert offer.locator(".voice-offer-words").inner_text() == "and bread"
    assert field.input_value() == "Buy oat milk, eggs", "an offer never changes the draft by itself"
    no_page_scroll(page)
    setup_browser.capture(page, f"voice-offer-{width}-{scheme}")
    offer.get_by_role("button", name="Insert").click()
    assert field.input_value() == "Buy oat milk, eggs and bread"
    assert len(sent_audio(page, state)) == 2 and page.evaluate("window.__nativeMicrophones") == 0
    assert not any(path == "/api/chat" for path, _ in subscription_ui["posts"]), "dictation never sends"
    # Esc cancels a recording; the engine menu turns dictation off and "+" offers it again.
    assert page.evaluate(NO_REAL_MICROPHONE), "a press cannot reach a real microphone"
    slot.locator(".voice-mic").click()
    stop.wait_for()
    field.focus()
    page.keyboard.press("Escape")
    slot.locator(".voice-mic").wait_for()
    assert len(state["uploads"]) == 2, "a cancelled recording uploads nothing"
    assert page.evaluate("[window.__microphones, window.__nativeMicrophones]") == [3, 0], "the fixture's oscillator"
    slot.locator(".voice-chevron").click()
    engines = page.locator(".voice-menu:not([data-leaving]):not(.voice-chooser)")
    engines.wait_for()
    assert engines.locator(".voice-menu-name").all_inner_texts() == ["Whisper", "Get another engine…", "Turn off dictation"]
    assert engines.locator("[aria-checked='true'] .voice-menu-line").inner_text() == "On this computer"
    engines.get_by_role("menuitem", name="Turn off dictation").click()
    slot.locator(".voice-mic").wait_for(state="detached")
    assert state["voice"]["stt"] == ""
    page.click("#page-chat #chat-plus")
    page.locator(".chat-plus-menu:not([data-leaving]) [data-plus-item='dictation']").wait_for()


def test_words_that_come_late_leave_the_cursor_in_the_field_the_owner_went_to(subscription_ui):
    """Stop, then Find in the same room while the engine still transcribes: the words join the draft at the caret saved
    at Stop, and what is typed meanwhile, its Enter too, stays in Find; it once went on in the draft and sent it. With
    the cursor in no field the draft takes it, as ever. Each recording is the fixture's oscillator."""
    state = {"whisper": True, "hold": True, "voice": {"stt": "whisper-voice:stt", "tts": "", "tts_voice": ""}}
    page = open_app(subscription_ui, width=1280, scheme="light", state=state)
    field, slot = page.locator("#page-chat #chat-input"), page.locator("#page-chat [data-composer-voice]")
    find = page.locator("#page-chat .chat-find-input")

    def dictate(at):
        field.focus()
        field.evaluate("(f, n) => f.setSelectionRange(n, n)", at)
        assert page.evaluate(NO_REAL_MICROPHONE), "a press cannot reach a real microphone"
        slot.locator(".voice-mic").click()
        slot.locator(".voice-stop:not([disabled])").wait_for()
        page.wait_for_timeout(500)
        slot.locator(".voice-stop").click()
        wait_until(lambda: state["held"], page)

    def words_come(words, draft):
        state["held"].pop().fulfill(content_type="application/json", body=json.dumps({"text": words}))
        page.wait_for_function("draft => document.querySelector('#page-chat #chat-input').value === draft", arg=draft)
        slot.locator(".voice-mic").wait_for()

    def has_cursor(node):
        return node.evaluate("node => node === document.activeElement")

    field.fill("Buy  today")
    dictate(at=4)
    page.click("#page-chat #chat-plus")
    page.locator(".chat-plus-menu:not([data-leaving]) [data-plus-item='search']").click()
    find.wait_for()
    page.keyboard.type("mi")
    words_come("oat milk", "Buy oat milk today")
    page.keyboard.type("lk")
    page.keyboard.press("Enter")
    assert (find.input_value(), has_cursor(find), field.input_value()) == ("milk", True, "Buy oat milk today")
    page.keyboard.press("Escape")
    find.wait_for(state="hidden")
    dictate(at=len("Buy oat milk today"))
    page.locator("#page-chat .chat-bubble.assistant .message p").last.click()
    assert not has_cursor(field), "the cursor in no field"
    words_come("please", "Buy oat milk today please")
    page.keyboard.type("!")
    assert (has_cursor(field), field.input_value()) == (True, "Buy oat milk today please!")
    assert page.evaluate("window.__nativeMicrophones") == 0
    assert not any(path == "/api/chat" for path, _ in subscription_ui["posts"]), "dictation never sends"


# The caret's line in the field, one row per line of the draft (`drift` checks that against the field's own extent):
# how much of its box shows in the field and on the screen, and whether a press at its middle reaches the field.
EDITING_LINE = r"""f => {
    const s = getComputedStyle(f), px = (v) => parseFloat(v) || 0, line = px(s.lineHeight);
    const rows = f.value.split('\n').length, row = f.value.slice(0, f.selectionEnd).split('\n').length - 1;
    const r = f.getBoundingClientRect(), origin = r.top + f.clientTop, y = px(s.paddingTop) + row * line;
    const top = origin + y - f.scrollTop, end = Math.min(origin + f.clientHeight, visualViewport.height);
    const middle = top + line / 2;
    return { value: f.value, selection: [f.selectionStart, f.selectionEnd], focused: document.activeElement === f,
        row, line, y, scroll: f.scrollTop, height: f.clientHeight,
        drift: f.scrollHeight - px(s.paddingTop) - rows * line - px(s.paddingBottom),
        seen: Math.min(top + line, end) - Math.max(top, origin),
        hit: middle >= origin && middle < end && document.elementFromPoint(r.left + r.width / 2, middle) === f };
}"""
INSERT_POINT = """b => { const r = b.getBoundingClientRect(), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
    return { x, y, reached: y < visualViewport.height && b.contains(document.elementFromPoint(x, y)) }; }"""


def test_dictated_words_and_a_left_offer_bring_the_editing_line_into_sight(subscription_ui):
    """A phone with its keyboard up and a long draft in its capped field (#4636, #4683). Words put in mid-draft by a
    real press on Insert push the caret past the field's end; an offer left with Escape, the focus on its Insert and
    the draft scrolled away, gives the field its focus back. Either way the field then shows the caret's line
    (composer.js `insertAtCursor`, voice_controls.js, chat_input_sizing.js `revealCaret`). Each recording is the
    engine's own MediaRecorder over the fixture's oscillator, its bytes the ones sent; nothing reaches the room."""
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    page.add_init_script(VIEWPORT)
    state = {"whisper": True, "hold": True, "voice": {"stt": "whisper-voice:stt", "tts": "", "tts_voice": ""}}
    open_app({**ui, "page": page}, width=390, scheme="light", state=state)
    field = page.locator("#page-chat #chat-input")
    slot = page.locator("#page-chat [data-composer-voice]")
    offer = page.locator("#page-chat .voice-offer")
    insert = offer.get_by_role("button", name="Insert", exact=True)
    draft = "\n".join(f"Row {n:02d} tail" for n in range(30))
    words = "\n".join(f"Voice {n:02d}" for n in range(12))
    at = draft.index("Row 12 tail") + len("Row 12")
    edited, caret = draft[:at] + "X" + draft[at:], at + 1
    ways = {}
    try:
        for way in ("insert", "escape"):
            field.fill(draft)
            field.focus()
            page.evaluate("window.__viewport(508)")  # the keyboard up: the field keeps its short cap
            page.wait_for_function("document.body.classList.contains('keyboard-open')")
            assert page.evaluate(NO_REAL_MICROPHONE), "a press cannot reach a real microphone"
            slot.locator(".voice-mic").click()
            stop = slot.locator(".voice-stop:not([disabled])")
            stop.wait_for()
            page.wait_for_timeout(500)
            stop.click()
            wait_until(lambda: state["held"], page)
            # The draft changes while it is transcribed, away from Stop's caret: the words wait in an offer.
            field.focus()
            field.evaluate("(f, n) => f.setSelectionRange(n, n)", at)
            page.keyboard.insert_text("X")
            state["held"].pop().fulfill(content_type="application/json", body=json.dumps({"text": words}))
            insert.wait_for()
            rest(page)
            if way == "insert":
                # The caret's line at the field's top, the inserted lines more than the rest of it holds.
                field.evaluate("(f, y) => { f.scrollTop = y - 4; }", field.evaluate(EDITING_LINE)["y"])
                rest(page)
                before = field.evaluate(EDITING_LINE)
                assert before["focused"] and before["seen"] >= before["line"] / 2, before
                assert before["y"] + words.count("\n") * before["line"] > before["scroll"] + before["height"], before
                point = insert.evaluate(INSERT_POINT)
                assert point["reached"], point
                page.touchscreen.tap(point["x"], point["y"])
                expected, end = edited[:caret] + " " + words + edited[caret:], caret + 1 + len(words)
            else:
                insert.evaluate("b => b.focus({ preventScroll: true })")
                field.evaluate("f => { f.scrollTop = 0; }")
                rest(page)
                before = field.evaluate(EDITING_LINE)
                assert not before["focused"] and before["seen"] <= 0, before
                page.keyboard.press("Escape")
                expected, end = edited, caret
            offer.wait_for(state="detached")
            rest(page)
            settle(page)
            ways[way] = {"before": before, "after": field.evaluate(EDITING_LINE), "expected": expected, "end": end}
            setup_browser.capture(page, f"voice-editing-line-{way}")
        microphones = page.evaluate("[window.__microphones, window.__nativeMicrophones]")
        sent = sent_audio(page, state)
    finally:
        page.close()
    assert microphones == [2, 0], ("each recording the fixture's oscillator, never the engine's capture", microphones)
    assert len(sent) == 2 and not any(path == "/api/chat" for path, _ in ui["posts"]), "dictation never sends"
    for way, each in ways.items():
        after = each["after"]
        assert abs(after["drift"]) <= 2, ("the case: one row per line of the draft", way, after)
        assert after["value"] == each["expected"] and after["selection"] == [each["end"]] * 2 and after["focused"], (
            "the words where the caret was, the caret after them in the focused field", way, each)
        assert after["seen"] >= after["line"] / 2 and after["hit"], ("the caret's line in sight", way, each)


@pytest.mark.parametrize("width,scheme", [(360, "light"), (1280, "dark")])
def test_read_aloud_reads_one_reply_shows_stop_and_offers_honest_voices(subscription_ui, width, scheme):
    state = {"device_voice": True}
    page = open_app(subscription_ui, width=width, scheme=scheme, state=state)
    answer = page.locator(".chat-bubble.assistant").first
    read = answer.locator("[data-message-action='read-aloud']")
    read.wait_for()
    controls = answer.locator(".chat-message-actions > *").evaluate_all(
        "nodes => nodes.map(node => node.dataset.messageAction || node.className.split(' ')[0])")
    assert controls == ["chat-message-reply", "read-aloud", "share", "chat-message-copy"], "beside Copy, Read aloud first"
    assert page.locator(".chat-bubble.user [data-message-action]").count() == 0
    assert read.get_attribute("aria-label") == "Read aloud"
    read.click()
    page.wait_for_function("window.__spoken.length === 1")
    assert page.evaluate("window.__spoken[0]") == {"text": "Milk and bread.", "voice": "v-local"}, "a local voice first"
    stop = answer.locator("[data-message-action='read-aloud'][aria-pressed='true']")
    stop.wait_for()
    assert stop.get_attribute("aria-label") == "Stop"
    setup_browser.capture(page, f"read-aloud-stop-{width}-{scheme}")
    stop.click()
    answer.locator("[data-message-action='read-aloud']:not([aria-pressed])").wait_for()
    assert page.evaluate("window.__cancels") >= 1
    # The row menu: Read aloud and its voice door, in words; voices say where they speak.
    answer.locator(".message").click(button="right")
    rows = page.locator(".chat-row-menu:not([data-leaving])")
    rows.wait_for()
    labels = rows.locator("[role=menuitem]").all_inner_texts()
    assert labels[-3:] == ["Read aloud", "Read aloud voice…", "Share"], labels
    rows.get_by_role("menuitem", name="Read aloud voice…").click()
    voices = page.locator(".voice-menu:not([data-leaving])")
    voices.wait_for()
    assert voices.locator(".voice-menu-name").all_inner_texts() == ["Automatic", "Local Anna", "Online Ben"]
    assert voices.locator(".voice-menu-line").all_inner_texts() == [
        "A voice on this device", "On this device · en-US", "Online voice · en-US"], "local only when the browser says so"
    box = voices.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= width + 0.5, box
    setup_browser.capture(page, f"read-aloud-voices-{width}-{scheme}")
    voices.get_by_role("menuitemradio", name="Online Ben").click()
    wait_until(lambda: state["voice"]["tts_voice"] == "v-net", page)
    page.wait_for_timeout(300)
    answer.locator("[data-message-action='read-aloud']").click()
    page.wait_for_function("window.__spoken.length === 2")
    assert page.evaluate("window.__spoken[1].voice") == "v-net", "the chosen voice reads"
    # Each paragraph is its own utterance: plain words, the code block announced and skipped.
    page.evaluate("""async () => {
        for (let i = 0; i < 6; i += 1) { window.__finishSpeech(); await new Promise((done) => setTimeout(done, 30)); }
    }""")
    answer.locator("[data-message-action='read-aloud']:not([aria-pressed])").wait_for()
    assert [row["text"] for row in page.evaluate("window.__spoken")[1:]] == ["Milk and bread.", "Code.", "That is all."]
    # Panic stops reading.
    answer.locator("[data-message-action='read-aloud']").click()
    stop.wait_for()
    cancels = page.evaluate("window.__cancels")
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:panic'))")
    page.wait_for_function(f"window.__cancels > {cancels}")
    page.wait_for_function("!document.querySelector(\".chat-bubble.assistant [data-message-action='read-aloud'][aria-pressed]\")")
    no_page_scroll(page)
