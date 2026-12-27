"""#2574: setup keeps the saved key of a server for that server's address alone.

The real server, page, Provider Test and discovery proxy over an isolated root: the saved address keeps its key on both
routes; another path is asked without it, and no request carrying the key reaches it.
"""
from __future__ import annotations

import json

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests.test_onboarding_legacy_endpoint_browser import _endpoint, _frame
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

SAVED_KEY = "sk-dedicated-pair-0123456789"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_setups_own_server_sends_a_saved_key_to_its_own_address_alone(direct_server_with_data, tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"endpoint-identity-{engine}", publish=True)
    with _endpoint(["listed-model"]) as (url, calls), sync_playwright() as pw:
        ui["stop_server"]()  # seed only while stopped
        path = ui["data_dir"] / "settings.json"
        settings = json.loads(path.read_text(encoding="utf-8"))
        settings.update({"OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "lab", "label": "Lab",
                                                    "base_url": url, "api_key": SAVED_KEY}],
                         **dict.fromkeys(("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"),
                                         "openai-compatible@lab::listed-model")})
        path.write_text(json.dumps(settings), encoding="utf-8")
        ui["start_server"]()
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page(viewport={"width": 980, "height": 780})
        uncaught = []
        page.on("pageerror", lambda error: uncaught.append(str(error)))
        for name, spelling, same in (("saved", url + "/", True), ("other-path", url[:-len("/v1")] + "/v2", False)):
            page.goto(ui["url"] + "/onboarding?builtin=1", wait_until="networkidle")
            page.click('[data-turn="home"]')
            page.click('[data-turn="local"]')
            page.click('[data-turn="server"]')
            address = page.locator('[data-form="url"]')
            expect(address).to_have_value(url)  # what the install already holds
            before = len(calls)
            address.fill(spelling)
            address.blur()
            page.fill('[data-form="serverModel"]', "listed-model")
            with page.expect_response("**/api/providers/test") as tested:
                page.click('[data-use="server"]')
            asked = tested.value.request.post_data_json
            assert (asked["connection"] == "lab") is same and SAVED_KEY not in json.dumps(asked), asked
            answered = page.locator('.step-title:text-is("You\u2019re in."), [data-use="server"]:has-text("Use it anyway"), [data-server-consent]:visible')
            answered.first.wait_for(timeout=30_000)
            _frame(page, evidence, name)
            sent = calls[before:]
            assert not [call for call in sent if call["path"].startswith("/v2") and call["authorization"]], sent
            assert f"Bearer {SAVED_KEY}" in {call["authorization"] for call in sent if call["method"] == "POST"} or not same, sent
        assert not uncaught
        browser.close()
