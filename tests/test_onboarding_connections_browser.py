"""Setup's keys and servers against a real Ouroboros: what the provider or the server is asked, and what Start saves."""
from __future__ import annotations

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest
from tests._wizard_walk import skip_to_review, untick_starter_skills

from ouroboros.test_evidence import diagnostic_directory
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.ui_console_errors import record_console_errors, record_failed_loads, unexpected_console_errors

pytestmark = [pytest.mark.ui_browser]


@contextmanager
def _server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            calls.append({"path": self.path, "authorization": self.headers.get("Authorization")})
            # At /props it names its program as llama.cpp does: a private server that names none sends only with
            # its connection's consent (ouroboros/llm_ollama_guard.py), and this journey is about routes and keys.
            body = json.dumps({"default_generation_settings": {"n_ctx": 2_000_000}, "total_slots": 1}
                              if self.path == "/props" else {"data": [{"id": "same-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            calls.append({"path": self.path, "authorization": self.headers.get("Authorization"), "model": body.get("model")})
            data = json.dumps({"id": "fixture", "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


# What a stand-in provider answers each key with; any key not here is refused, as a mistyped one is, and `_SLOW` only once
# the test lets it.
_ANSWERS = {"fixture-paid": 200, "fixture-unpaid": 402, "fixture-busy": 429, "fixture-down": 500}
_SLOW = "fixture-mistyped-slow"


@contextmanager
def _provider():
    """A provider of an OpenAI-shaped chat that knows its keys: its address, the keys it was asked with, the event its
    answer about `_SLOW` waits for, and the call that takes it off the network."""
    asked, answer = [], Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            key = self.headers.get("Authorization", "").removeprefix("Bearer ")
            asked.append(key)
            if key == _SLOW:
                answer.wait(timeout=60)
            status = _ANSWERS.get(key, 401)
            body = json.dumps({"id": "fixture", "object": "chat.completion", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}} if status == 200
                else {"error": {"message": "fixture"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def leave():
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", asked, answer, leave
    finally:
        leave()


def _frame(page, evidence, name):
    page.screenshot(path=str(evidence / f"{name}.png"), animations="disabled")
    return page.evaluate("""() => ({viewport: [innerWidth, innerHeight],
        body: [document.body.clientWidth, document.body.scrollWidth],
        scrollBodies: [...document.querySelectorAll('[data-settings-page], .wizard-content')]
            .filter(el => el.getBoundingClientRect().width).map(el => [el.clientWidth, el.scrollWidth]),
        overflow: [...document.querySelectorAll('input, select, .connection-row, .settings-provider-card')]
            .filter(el => el.getBoundingClientRect().width && el.getBoundingClientRect().right > innerWidth + 1)
            .map(el => ({tag: el.tagName, id: el.id, right: el.getBoundingClientRect().right}))})""")


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_first_run_on_a_server_of_ones_own_saves_its_route_and_its_key(direct_server_with_data, tmp_path, engine):
    """The real page, routes and atomic writer: the address lists its models, the server is asked once with the typed key,
    and Start saves one named connection, Main on it and nothing of another provider."""
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"own-server-{engine}", publish=True)
    (ui["data_dir"] / "settings.json").unlink()  # its absence is the first-install proof
    with _server() as (address, calls), sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page(viewport={"width": 1100, "height": 750})
        errors, failed = record_console_errors(page), record_failed_loads(page)
        page.goto(ui["url"] + "/onboarding", wait_until="networkidle")
        page.click('[data-turn="local"]')
        page.click('[data-turn="server"]')
        page.fill('[data-form="url"]', address)
        page.fill('[data-form="serverKey"]', "fixture-key")
        page.locator('[data-form="serverKey"]').blur()
        expect(page.locator('[data-form="serverModel"]')).to_have_value("same-model")  # the only one it lists
        _frame(page, evidence, "own-server")
        page.click('[data-use="server"]')
        title = page.locator(".step-title:visible")
        expect(title).to_have_text("You\u2019re in.", timeout=60_000)
        expect(page.locator(".signin-who")).to_contain_text("It answers")
        asked = [call for call in calls if call.get("model")]
        assert [(call["model"], call["authorization"]) for call in asked] == [("same-model", "Bearer fixture-key")]
        skip_to_review(page)
        untick_starter_skills(page)
        _frame(page, evidence, "review")
        with page.expect_response("**/api/onboarding/complete") as done:
            page.click("#next-btn")
        assert done.value.status == 200, done.value.text()
        page.wait_for_url(ui["url"] + "/")
        assert not unexpected_console_errors([entry for entry in errors if entry[1] != "/api/onboarding/subagents/preview"], failed), errors
        browser.close()
    saved = json.loads((ui["data_dir"] / "settings.json").read_text(encoding="utf-8"))
    rows = saved["OUROBOROS_CONNECTIONS"]
    [row] = json.loads(rows) if isinstance(rows, str) else rows
    assert (row["kind"], row["base_url"], row["api_key"]) == ("openai-compatible", address, "fixture-key")
    assert saved["OUROBOROS_MODEL"] == f"openai-compatible@{row['name']}::same-model"
    assert saved["OUROBOROS_MONTHLY_BUDGET_USD"] == 200 and saved["OUROBOROS_BUDGET_TIMEZONE"]
    assert not [key for key, value in saved.items() if key.endswith("_API_KEY") and value]


# As an engine reports a paste, without touching the clipboard this computer shares with its owner.
_PASTE = """([id, value]) => { const field = document.getElementById(id); field.focus(); field.value = value;
    field.dispatchEvent(new InputEvent('input', {bubbles: true, inputType: 'insertFromPaste'})); }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_setup_asks_the_provider_about_a_typed_key_and_stops_only_at_a_refused_one(direct_server_with_data, tmp_path, engine):
    """The real page, route and probe before anything is saved: only the provider is a stand-in, at the address the launch
    gives Cloud.ru. A key for an address of the install's own is not sent there unasked, so the page is then told that
    this one is the vendor's. Typing asks nothing; a finished key is asked about once; a refused one holds the button; a provider
    that is out of credits, limits, is down or cannot be reached says so and lets go; and the install is as new after it
    all as before."""
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"key-check-{engine}", publish=True)
    with _provider() as (address, asked, answer, leave), sync_playwright() as pw:
        ui["env"]["CLOUDRU_FOUNDATION_MODELS_BASE_URL"] = address
        ui["restart_server"]()
        (ui["data_dir"] / "settings.json").unlink()  # its absence is the first-install proof
        browser = getattr(pw, engine).launch(headless=True)

        def key_form(page):
            page.click('[data-turn="key"]')
            page.click("[data-provider]")
            page.get_by_role("menuitemradio", name="Cloud.ru Foundation Models").click()

        def open_keys(told=None):
            page = browser.new_page(viewport={"width": 980, "height": 752})  # an older desktop app's setup window inside
            errors, failed = record_console_errors(page), record_failed_loads(page)
            if told:
                page.route("**/onboarding", told)
            page.goto(ui["url"] + "/onboarding", wait_until="networkidle")
            key_form(page)
            return page, errors, failed

        def paste(typed):
            page.evaluate(_PASTE, ["cloudru-key", typed])

        def change():  # from "You're in." to the same form again
            page.click('[data-turn="home"]')
            key_form(page)

        page, *_ = open_keys()
        paste("fixture-mistyped")
        page.click('[data-use="key"]')
        title = page.locator(".step-title:visible")
        expect(title).to_have_text("Your key is saved.")
        assert asked == [], "nobody was shown where this key would go"
        expect(page.locator(".step-copy:visible")).to_have_text("I have not tried it yet, but you can go on.")
        page.close()

        def vendors_own(route):
            told, body = '"ownAddressKinds": ["cloudru"]', (reply := route.fetch()).text()
            assert told in body
            route.fulfill(response=reply, body=body.replace(told, '"ownAddressKinds": []'))

        page, errors, failed = open_keys(vendors_own)
        title = page.locator(".step-title:visible")
        key, line = page.locator("#cloudru-key"), page.locator('[data-key-check="cloudru-key"]')
        said, again = line.locator('[role="status"]'), line.get_by_role("button", name="Try again")
        use = page.locator('[data-use="key"]')
        expect(use).to_be_disabled()

        key.press_sequentially("fixture-mistyped")
        assert asked == [], "no letter is sent"
        room = page.locator(".signin-said")  # one place for the hint and the answer, so nothing moves under a press
        height = room.bounding_box()["height"]
        assert height > 0
        key.blur()
        refused = "Cloud.ru Foundation Models rejected this key. Copy it again or clear it."
        expect(said).to_have_text(refused, timeout=30_000)  # the server's first probe loads the provider's client
        expect(use).to_be_disabled()
        expect(key).to_have_attribute("aria-invalid", "true")
        expect(key).to_have_accessible_description(refused)
        _frame(page, evidence, "refused")

        for typed, words in (("fixture-unpaid", "This key has no credits"), ("fixture-busy", "Cloud.ru Foundation Models is limiting requests"),
                             ("fixture-down", "Cloud.ru Foundation Models is down right now")):
            paste(typed)
            expect(said).to_have_text(words)
            expect(again).to_be_visible()
            expect(use).to_be_enabled()
            assert room.bounding_box()["height"] == height, "the answer takes the room that was there"
        assert key.get_attribute("aria-invalid") is None
        _frame(page, evidence, "down")
        assert asked == ["fixture-mistyped", "fixture-unpaid", "fixture-busy", "fixture-down"], "each key once"
        with page.expect_response("**/api/providers/test") as tried:
            again.click()
        assert tried.value.request.post_data_json == {"provider_id": "cloudru", "overrides": {"CLOUDRU_FOUNDATION_MODELS_API_KEY": "fixture-down"}}
        expect(said).to_have_text("Cloud.ru Foundation Models is down right now")
        assert asked[4:] == ["fixture-down"], "Try again is one more question"

        # Typed and used at once: the press waits for the answer. Refused, it leaves the person on the key; taken, it
        # goes on by itself.
        key.fill(_SLOW)
        key.press("Enter")
        expect(use).to_have_attribute("aria-busy", "true")
        answer.set()
        expect(said).to_have_text(refused)
        expect(key).to_be_visible()
        key.fill("fixture-paid")
        use.click()
        expect(title).to_have_text("You\u2019re in.")
        expect(page.locator(".signin-who")).to_contain_text("Key works")
        assert asked[5:] == [_SLOW, "fixture-paid"]
        _frame(page, evidence, "in")
        change()
        expect(said).to_have_text("Works")
        use.click()
        expect(title).to_have_text("You\u2019re in.")
        assert asked[5:] == [_SLOW, "fixture-paid"], "an answered key is not asked about again"

        # Without a way to the provider nobody has judged the key: the line says so and the button goes on.
        change()
        leave()
        paste("fixture-offline")
        expect(said).to_have_text("Could not reach Cloud.ru Foundation Models")
        _frame(page, evidence, "unreachable")
        use.click()
        expect(title).to_have_text("Your key is saved.")
        expect(page.locator(".step-copy:visible")).to_have_text("Could not reach Cloud.ru Foundation Models. I have not tried it yet, but you can go on.")

        # Nothing was saved, and the install that asked is still a first one.
        assert not (ui["data_dir"] / "settings.json").exists()
        boot = page.request.get(ui["url"] + "/api/onboarding/bootstrap").json()["bootstrap"]
        assert boot["freshInstall"] is True and boot["initialState"]["cloudruKey"] == ""
        # An empty draft's preview is refused, as before; nothing else complains.
        assert not unexpected_console_errors([entry for entry in errors if entry[1] != "/api/onboarding/subagents/preview"], failed), errors
        browser.close()
