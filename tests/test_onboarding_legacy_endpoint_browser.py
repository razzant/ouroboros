"""Reopened setup over an older install's OPENAI_BASE_URL + OPENAI_API_KEY pair (#2497).

The real server, page, atomic writer and Settings over an isolated root: setup opens on the pair as who thinks, and a
Start that edits nothing keeps both fields byte for byte without manufacturing a dedicated pair.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from tests._wizard_walk import skip_to_review

from ouroboros.test_evidence import diagnostic_directory
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.settings_browser_helpers import open_settings
from tests.ui_console_errors import record_console_errors, record_failed_loads, unexpected_console_errors

pytestmark = [pytest.mark.ui_browser]

LEGACY_KEY = "sk-legacy-pair-0123456789"
EDITED_KEY = "sk-edited-legacy-pair-0123456789"


@contextmanager
def _endpoint(models):
    """An inert OpenAI-compatible server that records where each request went and with which auth. It names its
    program at ``/props`` as llama.cpp does: a private server that names none sends only with its connection's
    consent (``ouroboros/llm_ollama_guard.py``), and these journeys are about keys and addresses."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _answer(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            calls.append({"method": "GET", "path": self.path, "authorization": self.headers.get("Authorization")})
            if self.path == "/props":
                return self._answer({"default_generation_settings": {"n_ctx": 2_000_000}, "total_slots": 1})
            self._answer({"data": [{"id": model} for model in models]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            calls.append({"method": "POST", "path": self.path, "authorization": self.headers.get("Authorization"),
                          "model": body.get("model")})
            self._answer({"id": "fixture", "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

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


def _listed(calls):
    return [call for call in calls if call["method"] == "GET" and call["path"].endswith("/models")]


def _frame(page, evidence, name, element=None):
    """A full-viewport frame (and the element itself, when named) plus the overflow facts beside it."""
    page.screenshot(path=str(evidence / f"{name}.png"), animations="disabled")
    if element is not None:
        element.screenshot(path=str(evidence / f"{name}-element.png"), animations="disabled")
    return page.evaluate("""() => ({viewport: [innerWidth, innerHeight],
        body: [document.body.clientWidth, document.body.scrollWidth],
        overflow: [...document.querySelectorAll('input, select, .connection-row, .settings-provider-card, .harness-account-meta')]
            .filter(el => el.getBoundingClientRect().width && el.getBoundingClientRect().right > innerWidth + 1)
            .map(el => ({tag: el.tagName, id: el.id, right: el.getBoundingClientRect().right}))})""")


def _seed_legacy_install(ui, endpoint_url):
    """An older install: only the legacy pair reaches its server; seeded while the server is stopped."""
    ui["stop_server"]()
    path = ui["data_dir"] / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    for key in ("OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"):
        settings.pop(key, None)
    settings.update({
        "OPENAI_BASE_URL": endpoint_url, "OPENAI_API_KEY": LEGACY_KEY,
        "OUROBOROS_MODEL": "openai-compatible::legacy-model", "OUROBOROS_MODEL_LIGHT": "openai-compatible::legacy-model",
        "OUROBOROS_MODEL_FALLBACKS": "openai-compatible::legacy-model",
    })
    path.write_text(json.dumps(settings), encoding="utf-8")
    ui["start_server"]()
    return settings


def _test_row(page, row, verdict):
    """The row's real Test button: what the page asked, once its verdict is shown."""
    from playwright.sync_api import expect

    with page.expect_response('**/api/providers/test') as tested:
        row.locator('[data-connection-test]').click()
    expect(row.locator('[data-editor-result]')).to_have_text(verdict)
    return tested.value.request.post_data_json


def _legacy_test(url, key="***set***", **overrides):
    return {"provider_id": "openai-compatible", "api_key_setting": "OPENAI_API_KEY",
            "overrides": {**overrides, "OPENAI_BASE_URL": url, "OPENAI_API_KEY": key}}


def _sent(calls, method="POST"):
    return {call["authorization"] for call in calls if call["method"] == method}


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_reopened_setup_thinks_on_a_legacy_compatible_pair_and_leaves_it_as_it_is(direct_server_with_data, tmp_path, engine):
    """The pair of an older install is who thinks here: setup opens on it, and a Start that changed nothing writes nothing
    but the facts of the completion."""
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"legacy-endpoint-{engine}", publish=True)
    with _endpoint(["legacy-model", "second-model"]) as (legacy_url, legacy_calls), sync_playwright() as pw:
        _seed_legacy_install(ui, legacy_url)
        path = ui["data_dir"] / "settings.json"
        before = json.loads(path.read_text(encoding="utf-8"))
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page(viewport={"width": 980, "height": 780})  # an older desktop app's setup window
        errors, failed = record_console_errors(page), record_failed_loads(page)
        page.goto(ui["url"] + "/onboarding?builtin=1", wait_until="networkidle")
        expect(page.locator(".step-title:visible")).to_have_text("You\u2019re in.")
        _frame(page, evidence, "opened")
        skip_to_review(page)
        _frame(page, evidence, "review")
        with page.expect_response("**/api/onboarding/complete") as done:
            page.click("#next-btn")
        assert done.value.status == 200, done.value.text()
        page.wait_for_url(ui["url"] + "/")
        after = json.loads(path.read_text(encoding="utf-8"))
        changed = {key for key in {*before, *after} if before.get(key) != after.get(key)}
        assert changed <= {"OUROBOROS_ONBOARDING_COMPLETED_AT", "OUROBOROS_ONBOARDING_ATTEMPT_ID"}, changed
        assert not [call for call in legacy_calls if call["authorization"] not in (None, f"Bearer {LEGACY_KEY}")]
        assert not unexpected_console_errors(errors, failed), errors
        browser.close()


DEDICATED_KEY = "sk-dedicated-pair-9876543210"
MOVED = "Not ready — This server's address changed since its key was saved. Enter its key again to test the new address."


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("shape", ["legacy", "both-pairs"])
def test_settings_row_describes_the_pair_its_test_sends(direct_server_with_data, tmp_path, shape, engine):
    """Each key's Test follows the pair selected by its draft; editing withdraws the old verdict.

    The legacy address is a separate committed row now. Cross-card unsaved edits and Ready/cache-note
    labels belonged to the retired shared form.
    """
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"settings-pair-{shape}-{engine}", publish=True)
    with _endpoint(["legacy-model"]) as (legacy_url, legacy_calls), _endpoint(["other-model"]) as (other_url, other_calls), \
            _endpoint(["dedicated-model"]) as (dedicated_url, dedicated_calls), sync_playwright() as pw:
        if shape == "legacy":
            _seed_legacy_install(ui, legacy_url)
        else:
            ui["stop_server"]()
            path = ui["data_dir"] / "settings.json"
            settings = json.loads(path.read_text(encoding="utf-8"))
            settings.update(OPENAI_BASE_URL=legacy_url, OPENAI_API_KEY=LEGACY_KEY,
                            OPENAI_COMPATIBLE_BASE_URL=dedicated_url, OPENAI_COMPATIBLE_API_KEY=DEDICATED_KEY)
            path.write_text(json.dumps(settings), encoding="utf-8")
            ui["start_server"]()
        saved_before = (ui["data_dir"] / "settings.json").read_bytes()
        browser = getattr(pw, engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1087, "height": 740})
            page.goto(ui["url"], wait_until="domcontentloaded")
            official = open_settings(page, "accounts/key/openai")
            kept = official.locator('#s-openai').input_value()
            assert kept and kept != LEGACY_KEY
            official.locator('[data-settings-fold] > summary').click()
            expect(official.locator('[data-setting-row="OPENAI_BASE_URL"] input')).to_have_value(legacy_url)
            editor = open_settings(page, "accounts/key/openai-compatible")
            row = editor.locator('[data-connection-row]')
            base = row.locator('[data-connection-field="base_url"]')
            key = row.locator('[data-connection-field="api_key"]')
            result = row.locator('[data-editor-result]')
            expect(base).to_have_value(dedicated_url if shape == "both-pairs" else "")
            expected = {"provider_id": "openai-compatible", "api_key_setting": "OPENAI_COMPATIBLE_API_KEY", "overrides": {}}
            tested = _test_row(page, row, "Works")
            assert tested.pop("connection_edit").startswith("openai-compatible#")
            assert tested == (expected if shape == "both-pairs" else _legacy_test(legacy_url, kept))
            assert _sent(dedicated_calls if shape == "both-pairs" else legacy_calls) == {f"Bearer {DEDICATED_KEY if shape == 'both-pairs' else LEGACY_KEY}"}
            # A saved dedicated key cannot be sent to a newly typed destination without entering it again.
            base.fill(other_url)
            expect(result).to_have_text("")
            if shape == "both-pairs":
                _test_row(page, row, MOVED)
                assert not other_calls
            else:
                assert _test_row(page, row, "Works")["overrides"] == {"OPENAI_COMPATIBLE_BASE_URL": other_url}
                assert _sent(other_calls) == {None}
            key.fill(EDITED_KEY)
            expect(result).to_have_text("")
            _test_row(page, row, "Works")
            assert _sent(other_calls[-1:]) == {f"Bearer {EDITED_KEY}"}
            # Clearing the dedicated address sends through the saved legacy pair, not the dedicated draft key.
            base.fill("")
            sent = _test_row(page, row, "Works")
            assert sent["api_key_setting"] == "OPENAI_API_KEY"
            assert sent["overrides"]["OPENAI_BASE_URL"] == legacy_url
            assert _sent(legacy_calls[-1:]) == {f"Bearer {LEGACY_KEY}"}
            for width in (1087, 390):
                page.set_viewport_size({"width": width, "height": 740})
                row.scroll_into_view_if_needed()
                frame = _frame(page, evidence, f"key-test-{width}", row)
                assert not frame["overflow"] and frame["body"][1] <= width + 1
            assert (ui["data_dir"] / "settings.json").read_bytes() == saved_before
        finally:
            browser.close()
