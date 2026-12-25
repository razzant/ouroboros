"""Qualify the integration-secret form in the served SPA without a model call.

The page is the real interface (static ``web/``) in Chromium and WebKit. Its question card arrives
as the frame the real ``LocalChatBridge.send_quiz`` broadcasts for a ``showSecretHitl`` request;
its reads and saves reach the real ``POST /api/decisions/secret`` handler over a real task store and
a real Settings file (Playwright forwards the page's requests to the in-process app); its lifecycle
frames are the ones the bridge broadcasts; a reload reads the real chat-history endpoint, and a press
that checks its question first reads the real task detail. The full
``server.py`` process is not booted here. The canary matches no token pattern; each flow proves it
reached ``settings.json`` and nothing a page, a reply, storage or the data root keeps. Screenshots
go to ``OUROBOROS_UI_EVIDENCE_DIR``.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import owner_quiz
from ouroboros import secret_requests as sr
from ouroboros.task_results import write_task_result
from tests._phone_room_shared import telegram_sdk
from tests.test_secret_hitl import TASK, _write_skill
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, capture
from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]
CANARY = "zq7-CANARY-Ωlj3~p0+kx/2 browser"
CANARY_B = "Second·canary·browser-9"
STORAGE = "() => JSON.stringify([Object.entries(localStorage), Object.entries(sessionStorage)])"


@pytest.fixture(params=["chromium", "webkit"])
def engine_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        monkeypatch.setenv("OUROBOROS_UI_EVIDENCE_DIR", str(Path(root) / request.param))
    return request.getfixturevalue("subscription_ui")


@pytest.fixture
def backend(tmp_path, monkeypatch):
    import supervisor.message_bus as mb
    import supervisor.queue as q
    from ouroboros import config as cfg
    from ouroboros.gateway import secret_decision as sd
    from ouroboros.gateway import task_decision as td
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.tasks import api_task_get
    from ouroboros.skill_loader import save_enabled

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data / "settings.json")
    monkeypatch.setattr(cfg, "get_skills_repo_path", lambda: "")
    _write_skill(data)
    _write_skill(data, "mailer", env="FAKEPLUG_TOKEN", fields="  token: FAKEPLUG_TOKEN")
    save_enabled(data, "fakeplug", True)
    write_task_result(data, TASK, "running", chat_id=1)
    frames = []
    bridge = mb.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(mb, "DATA_DIR", data)
    monkeypatch.setattr(mb, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(mb, "publish_event", lambda *args: None)
    monkeypatch.setattr(mb, "get_bridge", lambda: bridge)
    live = {"task": True}
    monkeypatch.setattr(td, "_live_root_task", lambda task_id, holds_mail=False: (
        ({"id": task_id}, "") if live["task"] else (None, "task_not_live")))
    monkeypatch.setattr(q, "_task_drive_for_task", lambda task, task_id: data, raising=False)
    app = Starlette(routes=[Route("/api/decisions/secret", endpoint=sd.api_secret_decision, methods=["POST"]),
                            Route("/api/chat/history", endpoint=make_chat_history_endpoint(data)),
                            Route("/api/tasks/{task_id}", endpoint=api_task_get)])
    app.state.drive_root = data

    def ask():
        request = sr.resolve_secret_request(data, "fakeplug", ["botToken"])
        quiz_id = uuid.uuid4().hex
        owner_quiz.record_asked(data, TASK, quiz_id=quiz_id, question=sr.question_text(request), options=[],
                                wait_for_answer=True, chat_id=1, secret_request=request)
        before = len(frames)
        ok, _ = bridge.send_quiz(1, quiz_id=quiz_id, question=sr.question_text(request), options=[],
                                 task_id=TASK, wait_for_answer=True)
        assert ok
        [frame] = [frame for frame in frames[before:] if frame.get("type") == "quiz"]
        return quiz_id, frame

    return type("Backend", (), {"data": data, "frames": frames, "client": TestClient(app), "ask": staticmethod(ask),
                                "live": live, "hold": False, "drop": False})


def _open(page, backend):
    sockets, seen, held = [], [], []
    console = []
    page.on("console", lambda message: console.append(message.text))

    def forward(route, *, drop=False):
        response = backend.client.post("/api/decisions/secret", content=route.request.post_data,
                                       headers={"Content-Type": "application/json"})
        seen.append(response.text)
        if drop:
            route.abort("connectionreset")  # the server finished; the reply never reached the page
        else:
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def secret_route(route):
        if backend.hold and '"status"' not in (route.request.post_data or ""):
            held.append(route)
            return
        forward(route, drop=backend.drop and '"status"' not in (route.request.post_data or ""))

    def history_route(route):
        url = route.request.url
        response = backend.client.get(url[url.index("/api/chat/history"):])
        seen.append(response.text)
        # The served page proves its data profile; the real history endpoint here has no served UI to stamp it.
        body = {**response.json(), "profile_scope": PREVIEW_SCOPE} if response.status_code == 200 else response.json()
        route.fulfill(status=response.status_code, content_type="application/json", body=json.dumps(body))

    def task_route(route):
        # History asked for before the socket opened: the press reads its question again and sends nothing without it.
        url = route.request.url
        response = backend.client.get(url[url.index("/api/tasks/"):])
        seen.append(response.text)
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def socket_route(ws):
        sockets.append(ws)
        # A scoped page admits a socket's frames only after its profile proof, as the serving core sends it first.
        ws.send(json.dumps({"type": "connection_profile", "profile_scope": PREVIEW_SCOPE}))
        ws.send(json.dumps({"type": "heartbeat"}))

    page.route("**/api/state", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"supervisor_ready": True, "active_chat_activities": [], "projects": [], "sha": "secret-hitl"})))
    page.route("**/api/chat/history*", history_route)
    page.route("**/api/tasks/*", task_route)
    page.route("**/api/decisions/secret", secret_route)
    page.route_web_socket("**/ws", socket_route)
    return sockets, seen, held, forward, console


def _load(ui, page, backend):
    wired = _open(page, backend)
    page.goto(ui["url"])
    page.wait_for_selector("#chat-input")
    page.wait_for_function("scope => window.__ouroWs?.isConnected() && window.__ouroWs.servingProfileScope() === scope",
                           arg=PREVIEW_SCOPE)
    sockets = wired[0]
    push = lambda frame: sockets[-1].send(json.dumps(frame))  # noqa: E731 - the live socket of this load
    return (push, *wired[1:])


def _settings(backend):
    path = backend.data / "settings.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _push_states(backend, push, since=0):
    for live in [item for item in backend.frames[since:] if item.get("type") == "quiz_state"]:
        push(live)


def _no_canary(page, backend, seen, console, *values):
    texts = [page.content(), page.evaluate(STORAGE), "\n".join(console), *seen]
    for value in values:
        for text in texts:
            assert value not in text and json.dumps(value)[1:-1] not in text
        for path in backend.data.rglob("*"):
            if path.is_file() and not path.name.startswith("settings.json"):
                assert value.encode() not in path.read_bytes(), path


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("viewport", [{"width": 1148, "height": 808}, {"width": 390, "height": 844}])
def test_secret_form_first_fill_and_replace_screens(engine_ui, backend, viewport, theme):
    """The owner-visible states at the owner's sizes: card, first fill, Replace warning, saved card."""
    ui = engine_ui
    page = ui["page"]
    page.emulate_media(color_scheme=theme)
    page.set_viewport_size(viewport)
    push, seen, _held, _forward, console = _load(ui, page, backend)
    tag = f"{viewport['width']}x{viewport['height']}-{theme}"
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").wait_for()
    assert card.locator(".chat-secret-field-key").inner_text() == "Saved in Settings as FAKEPLUG_TOKEN"
    capture(page, f"secret-card-{tag}")
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.wait_for(state="visible")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    assert dialog.evaluate("node => getComputedStyle(node).backgroundColor").startswith("rgb(")
    readers = dialog.locator(".secret-request-reader").all_inner_texts()
    assert dialog.locator(".secret-request-readers-title").inner_text() == "Skills that request this setting:"
    assert readers == ["fakeplug · enabled · asks for FAKEPLUG_TOKEN · not allowed yet",
                       "mailer · disabled · asks for FAKEPLUG_TOKEN · not allowed yet"]
    ok = dialog.locator(".secret-request-ok")
    assert ok.inner_text() == "Save" and ok.is_disabled()
    dialog.locator("input.secret-request-input").fill(CANARY)
    assert ok.is_enabled()
    box = dialog.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= viewport["width"] + 0.5
    for selector in (".ui-modal-head", ".ui-modal-actions"):
        region = dialog.locator(selector).bounding_box()
        assert region["y"] >= 0 and region["y"] + region["height"] <= viewport["height"]
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    capture(page, f"secret-form-first-fill-{tag}")
    dialog.locator(".secret-request-show").click()  # the typed draft only
    dialog.locator(".settings-secret-value").filter(has_text=CANARY).wait_for()
    dialog.locator(".secret-request-show").click()
    assert dialog.locator(".settings-secret-value").inner_text() == ""
    since = len(backend.frames)
    ok.click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-status").filter(has_text="Saved to Settings: botToken").wait_for()
    capture(page, f"secret-card-saved-{tag}")
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY

    second, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{second}"]')
    card.locator(".chat-secret-open").click()
    dialog.wait_for(state="visible")
    dialog.locator(".secret-request-key").filter(has_text="a value is set (hidden)").wait_for()
    assert dialog.locator(".secret-request-ok").inner_text() == "Replace"
    warning = dialog.locator(".secret-request-warning").inner_text()
    assert warning == ("Replace overwrites the saved value; it cannot be restored from here. "
                       "Other skills’ permissions stay the same.")
    dialog.locator("input.secret-request-input").fill(CANARY_B)
    capture(page, f"secret-form-replace-{tag}")
    dialog.locator(".secret-request-close").click()
    _no_canary(page, backend, seen, console, CANARY, CANARY_B)


def test_a_key_saved_elsewhere_turns_save_into_replace_and_keeps_the_draft(engine_ui, backend):
    ui = engine_ui
    page = ui["page"]
    push, seen, _held, _forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    field = dialog.locator("input.secret-request-input")
    field.fill(CANARY_B)
    # Another request (another task, another window) saves the key while this form is open.
    other, _ = backend.ask()
    observed = {"botToken": False}
    response = backend.client.post("/api/decisions/secret", json={"request_id": "elsewhere", "observed": observed,
        "decision_id": f"quiz:{TASK}:{other}", "values": {"botToken": CANARY}})
    assert response.status_code == 200
    dialog.locator(".secret-request-ok").click()
    dialog.locator(".secret-request-error").filter(has_text="after the form opened, so your entry was not saved").wait_for()
    assert field.input_value() == CANARY_B, "the draft survives the refusal"
    # Focus stays in the form (WebKit focuses the panel, not a clicked button), never the page behind it.
    assert page.evaluate("document.querySelector('.secret-request-dialog').contains(document.activeElement)")
    assert dialog.locator(".secret-request-ok").inner_text() == "Replace"
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    capture(page, "secret-form-stale-now-replace")
    since = len(backend.frames)
    dialog.locator(".secret-request-ok").click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-status").filter(has_text="Replaced in Settings: botToken").wait_for()
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY_B
    ui["errors"].watch(page, navigates=True)
    page.reload()
    page.wait_for_selector("#chat-input")
    page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"] .chat-secret-status').filter(
        has_text="Replaced in Settings").wait_for()
    _no_canary(page, backend, seen, console, CANARY, CANARY_B)


def test_a_lost_reply_stays_unknown_until_status_and_duplicate_presses_send_once(engine_ui, backend):
    ui = engine_ui
    page = ui["page"]
    push, seen, held, forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    dialog.locator("input.secret-request-input").fill(CANARY)
    backend.hold = True
    ok = dialog.locator(".secret-request-ok")
    ok.click()
    page.wait_for_function("document.querySelector('.secret-request-ok')?.textContent === 'Saving…'")
    ok.click(force=True)  # a second press while the first is in flight sends nothing
    assert card.locator(".chat-quiz-mark").get_attribute("data-hue") == "neutral"
    capture(page, "secret-form-saving")
    assert len(held) == 1
    backend.hold = False
    forward(held.pop(), drop=True)  # the save landed; its reply was lost
    dialog.locator(".secret-request-error").filter(has_text="its result is unknown").wait_for()
    assert ok.is_disabled() and dialog.locator(".secret-request-check").is_visible()
    capture(page, "secret-form-unknown")
    dialog.locator(".secret-request-check").click()
    dialog.wait_for(state="detached")
    card.locator(".chat-secret-status").filter(has_text="Saved to Settings").wait_for()
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    assert len([text for text in seen if '"secret_filled"' in text]) == 2  # the dropped reply and the status read
    _no_canary(page, backend, seen, console, CANARY)


def test_close_waits_for_a_save_in_flight_and_its_refusal_leaves_a_live_form(engine_ui, backend):
    """Close, like Escape and a click outside, waits for the reply that settles a save; a refusal then
    leaves Save live on the reply's fresh facts. A form closed and reopened mid-save stayed loading."""
    ui = engine_ui
    page = ui["page"]
    push, seen, held, forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    dialog.locator("input.secret-request-input").fill(CANARY_B)
    backend.hold = True
    dialog.locator(".secret-request-ok").click()
    page.wait_for_function("document.querySelector('.secret-request-ok')?.textContent === 'Saving…'")
    assert dialog.locator(".secret-request-close").is_disabled()
    assert dialog.locator(".secret-request-cancel").is_disabled()
    dialog.locator(".secret-request-close").click(force=True)
    dialog.locator(".secret-request-cancel").click(force=True)
    page.keyboard.press("Escape")
    page.mouse.click(4, 4)  # the backdrop, outside the panel
    assert dialog.is_visible(), "the form waits for the reply that settles it"
    capture(page, "secret-form-saving-close-waits")
    # Another request saves the key meanwhile, so the held save is refused with fresh facts.
    other, _ = backend.ask()
    assert backend.client.post("/api/decisions/secret", json={"request_id": "elsewhere", "observed": {"botToken": False},
                               "decision_id": f"quiz:{TASK}:{other}", "values": {"botToken": CANARY}}).status_code == 200
    backend.hold = False
    forward(held.pop())
    dialog.locator(".secret-request-error").filter(has_text="after the form opened, so your entry was not saved").wait_for()
    ok = dialog.locator(".secret-request-ok")
    assert ok.inner_text() == "Replace" and ok.is_enabled()
    assert dialog.locator(".secret-request-close").is_enabled()
    assert not dialog.locator(".secret-request-check").is_visible()
    capture(page, "secret-form-refused-after-held-save")
    since = len(backend.frames)
    ok.click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-status").filter(has_text="Replaced in Settings: botToken").wait_for()
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY_B
    _no_canary(page, backend, seen, console, CANARY, CANARY_B)


def test_telegrams_back_hides_the_form_and_waits_for_a_save_in_flight(engine_ui, backend):
    """On a phone in Telegram the open form is a layer of the shell (layers.js ``bindDialogLayer``): Telegram shows its Back,
    which hides the form as Close does. While a save is in flight the form, its layer and that Back stay until the reply
    settles it; then Telegram's Close returns."""
    page = engine_ui["page"]
    page.set_viewport_size({"width": 390, "height": 844})
    page.add_init_script(telegram_sdk())
    push, seen, held, forward, console = _load(engine_ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    dialog = page.locator(".secret-request-dialog")
    back = "() => Telegram.WebApp.BackButton.callback()"
    shown = "() => [Telegram.WebApp.BackButton.isVisible, window.__ouroLayers.size()]"  # Back and not Close, the layers
    card.locator(".chat-secret-open").wait_for()
    assert page.evaluate(shown) == [False, 0]
    card.locator(".chat-secret-open").click()
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    assert page.evaluate(shown) == [True, 1]
    page.evaluate(back)
    dialog.wait_for(state="detached")
    assert page.evaluate(shown) == [False, 0]
    card.locator(".chat-secret-open").click()
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    dialog.locator("input.secret-request-input").fill(CANARY)
    backend.hold = True
    dialog.locator(".secret-request-ok").click()
    page.wait_for_function("document.querySelector('.secret-request-ok')?.textContent === 'Saving…'")
    page.evaluate(back)
    assert dialog.is_visible() and page.evaluate(shown) == [True, 1], "the form waits for the reply that settles it"
    capture(page, "secret-form-telegram-saving")
    backend.hold = False
    since = len(backend.frames)
    forward(held.pop())
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-status").filter(has_text="Saved to Settings: botToken").wait_for()
    assert page.evaluate(shown) == [False, 0]
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    _no_canary(page, backend, seen, console, CANARY)


def test_a_held_save_releases_the_owner_after_the_wait_and_its_late_reply_settles(engine_ui, backend):
    """One real held response over the default 15 s wait, in both engines: the page stops holding Close,
    offers Check status and resends nothing; the server's late reply then settles the card."""
    ui = engine_ui
    page = ui["page"]
    push, seen, held, forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    dialog.locator("input.secret-request-input").fill(CANARY)
    backend.hold = True
    ok = dialog.locator(".secret-request-ok")
    ok.click()
    page.wait_for_function("document.querySelector('.secret-request-ok')?.textContent === 'Saving…'")
    assert dialog.locator(".secret-request-close").is_disabled()
    dialog.locator(".secret-request-error").filter(has_text="was not confirmed").wait_for(timeout=30000)
    assert dialog.locator(".secret-request-close").is_enabled() and dialog.locator(".secret-request-cancel").is_enabled()
    assert ok.is_disabled() and dialog.locator(".secret-request-check").is_visible()
    assert card.locator(".chat-quiz-mark").get_attribute("data-hue") == "neutral"
    capture(page, "secret-form-held-save-released")
    ok.click(force=True)
    dialog.locator("input.secret-request-input").press("Enter")
    assert len(held) == 1, "an unconfirmed save is never resent"
    dialog.locator(".secret-request-close").click()  # Close is available again
    dialog.wait_for(state="detached")
    assert page.locator("input.secret-request-input").count() == 0
    backend.hold = False
    since = len(backend.frames)
    forward(held.pop())  # the late reply of the same save
    card.locator(".chat-secret-status").filter(has_text="Saved to Settings").wait_for()
    _push_states(backend, push, since)
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    assert len([text for text in seen if '"secret_filled"' in text]) == 1
    _no_canary(page, backend, seen, console, CANARY)


def test_close_is_not_cancel_reload_reopens_empty_and_cancel_is_recorded(engine_ui, backend):
    ui = engine_ui
    page = ui["page"]
    push, seen, _held, _forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    dialog = page.locator(".secret-request-dialog")
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    open_button = card.locator(".chat-secret-open")
    open_button.click()
    dialog.wait_for(state="visible")
    dialog.locator("input.secret-request-input").fill(CANARY)
    dialog.locator(".secret-request-cancel").click()  # footer Close is dismissal, not cancellation
    dialog.wait_for(state="detached")
    assert owner_quiz.quiz_states(backend.data, TASK)[quiz_id]["state"] == "open"
    open_button.click()
    assert dialog.locator("input.secret-request-input").input_value() == ""
    page.keyboard.press("Escape")
    dialog.wait_for(state="detached")
    ui["errors"].watch(page, navigates=True)
    page.reload()
    page.wait_for_selector("#chat-input")
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").wait_for()
    assert page.locator(".secret-request-dialog").count() == 0  # a replay never opens it by itself
    card.locator(".chat-secret-cancel").click()
    card.locator(".chat-secret-actions").wait_for(state="detached")
    assert "FAKEPLUG_TOKEN" not in _settings(backend)
    assert owner_quiz.quiz_states(backend.data, TASK)[quiz_id]["secret_outcome"]["event"] == "secret_cancelled"
    # Of everything the page sent, one decision was recorded, and it saved nothing.
    assert [json.loads(text)["saved"] for text in seen if '"saved":' in text] == [False]
    capture(page, "secret-card-cancelled")
    _no_canary(page, backend, seen, console, CANARY)


def test_a_finished_task_keeps_the_form_and_a_late_save_is_recorded(engine_ui, backend):
    ui = engine_ui
    page = ui["page"]
    push, seen, _held, _forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    owner_quiz.reconcile_terminal(backend.data, TASK)
    backend.live["task"] = False
    push({"type": "quiz_state", "quiz_id": quiz_id, "task_id": TASK, "state": "expired_terminal",
          "ts": "2026-11-02T00:00:00Z", "chat_id": 1})
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-status").filter(has_text="it does not resume that work").wait_for()
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-late").filter(has_text="has finished").wait_for()
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    dialog.locator("input.secret-request-input").fill(CANARY)
    capture(page, "secret-form-after-task-finished")
    since = len(backend.frames)
    dialog.locator(".secret-request-ok").click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-status").filter(has_text="The task had already finished; nothing was resumed.").wait_for()
    block = owner_quiz.quiz_states(backend.data, TASK)[quiz_id]
    assert block["answered_after_terminal"] is True and block["delivery"]["route"] == "history"
    _no_canary(page, backend, seen, console, CANARY)


@pytest.mark.parametrize("held", [True, False])
def test_a_remote_settlement_moves_focus_to_the_question_only_if_the_form_held_it(engine_ui, backend, held):
    """Another window saves while this form's input (or the composer) has focus: the lifecycle frame closes the form."""
    ui = engine_ui
    page = ui["page"]
    push, seen, _held, _forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    field = dialog.locator("input.secret-request-input")
    field.fill(CANARY)
    (field if held else page.locator("#chat-input")).focus()
    since = len(backend.frames)
    assert backend.client.post("/api/decisions/secret", json={
        "request_id": "elsewhere", "observed": {"botToken": False}, "decision_id": f"quiz:{TASK}:{quiz_id}",
        "values": {"botToken": CANARY_B}}).status_code == 200
    _push_states(backend, push, since)
    dialog.wait_for(state="detached")
    card.locator(".chat-secret-status").filter(has_text="Saved to Settings").wait_for()
    focused = page.evaluate("""() => { const node = document.activeElement;
        return { question: Boolean(node?.classList?.contains('chat-quiz-question')), id: node?.id || '', body: node === document.body }; }""")
    if held:
        assert focused["question"] and not focused["body"], focused
    else:
        assert focused["id"] == "chat-input", focused
    capture(page, f"secret-form-remote-settled-focus-{'held' if held else 'elsewhere'}")
    _no_canary(page, backend, seen, console, CANARY, CANARY_B)


def test_another_window_settles_an_open_form(engine_ui, backend):
    ui = engine_ui
    first = ui["page"]
    push_first, seen_first, *_rest = _load(ui, first, backend)
    second = ui["new_page"](viewport={"width": 1148, "height": 808})
    push_second, seen_second, _held, _forward, console = _load(ui, second, backend)
    quiz_id, frame = backend.ask()
    push_first(frame)
    push_second(frame)
    for page in (first, second):
        page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"] .chat-secret-open').click()
        page.locator(".secret-request-key").filter(has_text="not set").wait_for()
    second.locator("input.secret-request-input").fill(CANARY_B)
    first.locator("input.secret-request-input").fill(CANARY)
    since = len(backend.frames)
    first.locator(".secret-request-ok").click()
    first.locator(".secret-request-dialog").wait_for(state="detached")
    _push_states(backend, push_second, since)
    second.locator(".secret-request-dialog").wait_for(state="detached")
    second.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"] .chat-secret-status').filter(
        has_text="Saved to Settings").wait_for()
    assert _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    _no_canary(second, backend, seen_second + seen_first, console, CANARY, CANARY_B)
    second.close()


def _skill_state(backend, *, admitted):
    """Nothing chosen for fakeplug's switch; its files reviewed clean, or not reviewed yet."""
    from ouroboros.skill_loader import SkillReviewState, find_skill, save_review_state, skill_state_dir_path

    (skill_state_dir_path(backend.data, "fakeplug") / "enabled.json").unlink()
    if admitted:
        skill = find_skill(backend.data, "fakeplug")
        save_review_state(backend.data, "fakeplug", SkillReviewState(status="clean", content_hash=skill.content_hash))


def _allow_form(ui, page, backend):
    push, seen, _held, _forward, console = _load(ui, page, backend)
    quiz_id, frame = backend.ask()
    push(frame)
    card = page.locator(f'.chat-quiz-card[data-quiz-id="{quiz_id}"]')
    card.locator(".chat-secret-open").click()
    dialog = page.locator(".secret-request-dialog")
    dialog.locator(".secret-request-key").filter(has_text="not set").wait_for()
    allow = dialog.locator(".secret-request-allow")
    allow.wait_for(state="visible")
    return push, seen, console, card, dialog, allow


@pytest.mark.parametrize("viewport", [{"width": 1148, "height": 808}, {"width": 390, "height": 844}])
def test_save_and_allow_screens(engine_ui, backend, viewport):
    """The explicit allow beside Save: what the press changes, said before it; the save, the access and the switch
    said apart after it. Enter and Save keep the plain save; no other reader of the key gains anything."""
    from ouroboros.skill_grant_follow import allow_installation
    from ouroboros.skill_loader import find_skill, grant_status_for_skill, load_enabled

    ui = engine_ui
    page = ui["page"]
    page.set_viewport_size(viewport)
    _skill_state(backend, admitted=True)
    push, seen, console, card, dialog, allow = _allow_form(ui, page, backend)
    tag = f"{viewport['width']}x{viewport['height']}"
    assert allow.inner_text() == "Save, allow and turn on fakeplug"
    assert dialog.locator(".secret-request-ok").inner_text() == "Save"
    note = dialog.locator(".secret-request-allow-note").inner_text()
    skill = find_skill(backend.data, "fakeplug")
    assert "FAKEPLUG_TOKEN" in note
    assert allow_installation(backend.data, skill) in note
    assert skill.content_hash[:12] in note
    assert allow.is_disabled()
    dialog.locator("input.secret-request-input").fill(CANARY)
    assert allow.is_enabled()
    for selector in (".ui-modal-actions", ".secret-request-allow", ".secret-request-ok"):
        region = dialog.locator(selector).bounding_box()
        assert region["x"] >= 0 and region["x"] + region["width"] <= viewport["width"] + 0.5, selector
        assert region["y"] >= 0 and region["y"] + region["height"] <= viewport["height"], selector
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    capture(page, f"secret-allow-form-{tag}")
    since = len(backend.frames)
    allow.click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    card.locator(".chat-secret-outcome-line").filter(has_text="fakeplug was on").wait_for()
    assert card.locator(".chat-secret-status").inner_text() == "Saved to Settings: botToken."
    assert card.locator(".chat-secret-outcome-line").filter(has_text="Granted FAKEPLUG_TOKEN to fakeplug").count() == 1
    # The readers as the grant left them: the allowed skill beside the one that was not.
    assert card.locator(".chat-secret-reader").filter(has_text="fakeplug · was on").filter(
        has_text="was allowed to read it").count() == 1
    assert card.locator(".chat-secret-reader").filter(has_text="mailer · was off").filter(
        has_text="was not allowed").count() == 1
    capture(page, f"secret-allow-saved-{tag}")
    assert grant_status_for_skill(backend.data, find_skill(backend.data, "fakeplug"))["granted_keys"] == ["FAKEPLUG_TOKEN"]
    assert grant_status_for_skill(backend.data, find_skill(backend.data, "mailer"))["granted_keys"] == []
    assert load_enabled(backend.data, "fakeplug") is True and _settings(backend)["FAKEPLUG_TOKEN"] == CANARY
    _no_canary(page, backend, seen, console, CANARY)


@pytest.mark.parametrize("viewport", [{"width": 1148, "height": 808}, {"width": 390, "height": 844}])
def test_save_and_allow_for_files_not_reviewed_waits_for_their_review(engine_ui, backend, viewport):
    """The press waits for exactly these files, the ordinary review grants it once, and the settled result (with the
    readers as they were then) is what a reload reads back from history: no form actions come back."""
    from types import SimpleNamespace

    from ouroboros.skill_grant_follow import consent_of
    from ouroboros.skill_loader import find_skill, grant_status_for_skill, load_enabled
    from tests.test_secret_hitl import _review_clean

    ui = engine_ui
    page = ui["page"]
    page.set_viewport_size(viewport)
    theme = "dark" if viewport["width"] == 390 else "light"
    page.emulate_media(color_scheme=theme)
    tag = f"{viewport['width']}x{viewport['height']}-{theme}"
    _skill_state(backend, admitted=False)
    push, seen, console, card, dialog, allow = _allow_form(ui, page, backend)
    assert "explicitly accepted" in dialog.locator(".secret-request-allow-note").inner_text()
    dialog.locator("input.secret-request-input").fill(CANARY)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    capture(page, f"secret-allow-waits-form-{tag}")
    since = len(backend.frames)
    allow.click()
    dialog.wait_for(state="detached")
    _push_states(backend, push, since)
    awaiting = card.locator(".chat-secret-outcome-line").filter(has_text="these exact files")
    awaiting.wait_for()
    assert grant_status_for_skill(backend.data, find_skill(backend.data, "fakeplug"))["granted_keys"] == []
    assert not load_enabled(backend.data, "fakeplug")
    assert consent_of(backend.data, "fakeplug")["keys"] == ["FAKEPLUG_TOKEN"]
    capture(page, f"secret-allow-waits-saved-{tag}")

    since = len(backend.frames)
    _review_clean(SimpleNamespace(root=backend.data))  # the ordinary exact-file review lifecycle, synthetic verdict
    _push_states(backend, push, since)
    granted = card.locator(".chat-secret-outcome-line").filter(has_text="Granted FAKEPLUG_TOKEN to fakeplug")
    granted.wait_for()
    awaiting.wait_for(state="detached")
    assert card.locator(".chat-secret-reader").filter(has_text="mailer · was off").filter(
        has_text="was not allowed").count() == 1
    assert load_enabled(backend.data, "fakeplug") and not consent_of(backend.data, "fakeplug")
    capture(page, f"secret-allow-fulfilled-{tag}")
    page.reload()
    granted.wait_for()  # the real chat-history read, not this test's frames
    assert card.locator(".chat-secret-actions").count() == 0
    assert card.locator(".chat-secret-reader").filter(has_text="fakeplug · was on").filter(
        has_text="was allowed").count() == 1
    _no_canary(page, backend, seen, console, CANARY)
