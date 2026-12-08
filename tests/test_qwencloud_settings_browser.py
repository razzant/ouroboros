"""QwenCloud on the real Settings path (#5018): Add key → Save → reopen → Test → a hand-typed model in Main.

The page is the shipped one; ``GET``/``POST /api/settings``, the Safety-model write and ``POST /api/providers/test``
reach the real gateway handlers over a temp data dir (``real_settings``). Nothing leaves the process: the Test has
no model to send to, and any model request or model-list read it made would be recorded below and fail the test.
"""
from __future__ import annotations

import pytest

from ouroboros.provider_models import CONNECTIONS_KEY
from tests import test_main_connection_choice_browser as choice
from tests.settings_browser_helpers import open_entry, open_settings, settings_page

pytestmark = [pytest.mark.ui_browser]
subscription_ui, role_ui, real_settings = choice.subscription_ui, choice.role_ui, choice.real_settings
SINGAPORE = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
FRANKFURT = "https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1"
KEY = "sk-qwen-synthetic"


@pytest.fixture
def qwen_ui(real_settings, monkeypatch):
    """``real_settings`` with the real Provider Test handler; every send it attempts is recorded, never made."""
    from urllib.parse import urlparse

    from starlette.routing import Route

    from ouroboros.gateway import models
    from ouroboros.llm import LLMClient

    sends = []
    monkeypatch.setattr(models, "_discover_provider_test_model", lambda *a, **k: sends.append(("list", a)) or "")
    monkeypatch.setattr(LLMClient, "probe_provider_readiness",
                        lambda self, *a, **k: sends.append(("model", a)) or {"ok": False, "error": "sent"})
    client = real_settings["client"]
    client.app.router.routes.append(Route("/api/providers/test", models.api_provider_test, methods=["POST"]))

    def forward(route):
        request = route.request
        headers = {k: v for k, v in request.headers.items() if k.lower() == "content-type" or k.lower().startswith("x-ouroboros-")}
        response = client.post(urlparse(request.url).path, content=request.post_data_buffer, headers=headers)
        real_settings["exchanges"].append(("POST", "/api/providers/test", request.post_data_json, response.status_code,
                                           response.json()))
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    real_settings["page"].route("**/api/providers/test", forward)
    return {**real_settings, "sends": sends}


def test_qwencloud_key_from_add_key_to_a_hand_typed_main_model(qwen_ui):
    from playwright.sync_api import expect

    ui = qwen_ui
    choice._seed(ui, {"DEEPSEEK_API_KEY": "sk-deepseek-synthetic"})
    page = choice._open(ui, "accounts")
    open_settings(page, "accounts").locator('[data-open-path="accounts/key/new"]').click()
    editor = settings_page(page, "accounts/key/new")
    editor.get_by_label("Provider", exact=True).select_option("qwencloud")
    expect(editor.locator("[data-connection-label]")).to_have_value("QwenCloud")
    expect(editor.get_by_role("textbox", name="OpenAI Compatible Base URL", exact=True)).to_have_value(SINGAPORE)
    expect(editor.locator("[data-qwencloud-note]")).to_contain_text("Create the API key in the same region")
    choice.roles.capture(page, "qwencloud-add-key")

    # No key yet: Save sends nothing and says what is missing.
    before = len(ui["exchanges"])
    editor.locator("[data-editor-save]").click()
    expect(editor.locator("[data-editor-result]")).to_contain_text("QwenCloud: enter the API key")
    assert not [e for e in ui["exchanges"][before:] if e[0] == "POST"]

    editor.locator('[data-connection-field="api_key"]').fill(KEY)
    editor.locator("[data-editor-save]").click()  # a new key's Save returns to the list, where its row now stands
    expect(settings_page(page, "accounts").locator('[data-entry-id="openai-compatible@qwencloud"]')).to_be_visible()
    [row] = choice._disk(ui)[CONNECTIONS_KEY]
    assert {k: row.get(k) for k in ("kind", "name", "label", "base_url", "api_key", "profile")} == {
        "kind": "openai-compatible", "name": "qwencloud", "label": "QwenCloud", "base_url": SINGAPORE, "api_key": KEY,
        "profile": "qwencloud"}
    assert not any(str(value).startswith("openai-compatible@qwencloud") for value in choice._disk(ui).values()), \
        "adding the key chooses no model for any role"

    # Reopened: QwenCloud's words because of its saved profile; the key stays masked.
    key = open_entry(page, "openai-compatible@qwencloud")
    expect(key.locator("[data-qwencloud-note]")).to_be_visible()
    expect(key.locator('[data-connection-field="base_url"]')).to_have_value(SINGAPORE)
    assert KEY not in key.inner_text()
    # Test with no role naming a model: the real handler sends nothing and says which model to enter.
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("No model chosen: QwenCloud publishes no model list")
    assert ui["sends"] == []
    # Another region with the kept key: the page holds the Save, and the server refuses it on its own as well.
    key.locator('[data-connection-field="base_url"]').fill(FRANKFURT)
    before = len(ui["exchanges"])
    key.locator("[data-editor-save]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("a key works only in the region it was created in")
    assert not [e for e in ui["exchanges"][before:] if e[0] == "POST"]
    shown = choice._read(ui)
    moved = [{**entry, "base_url": FRANKFURT} for entry in shown[CONNECTIONS_KEY]]
    refused = ui["client"].post("/api/settings", json={CONNECTIONS_KEY: moved})
    assert refused.status_code == 409 and refused.json()["code"] == "QWENCLOUD_KEY_ADDRESS_CHANGED"
    assert choice._disk(ui)[CONNECTIONS_KEY][0]["base_url"] == SINGAPORE

    # Models → Main: choose this key and type the model by hand; it is saved as typed.
    page = choice._open(ui, "models/role/main")
    main = choice._choose_main(page, source="api:openai-compatible@qwencloud", model="qwen3.8-flash")
    choice.roles.capture(page, "qwencloud-main-model")
    choice._save(ui)
    assert choice._disk(ui)["OUROBOROS_MODEL"] == "openai-compatible@qwencloud::qwen3.8-flash"
    assert ui["sends"] == []
    expect(main.locator("[data-model-role-model]")).to_have_value("qwen3.8-flash")
