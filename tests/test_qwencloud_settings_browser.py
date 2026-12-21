"""QwenCloud on the real Settings path (#5018): Add key → Save → reopen → Test → a hand-typed model in Main.

The page is the shipped one; ``GET``/``POST /api/settings``, the Safety-model write and ``POST /api/providers/test``
reach the real gateway handlers over a temp data dir (``real_settings``). Nothing leaves the process: a Test without
a model sends nothing, any model request or model-list read it made would be recorded below and fail the test, and
the Kimi Code key's Test, once Main chose its model, meets a synthetic reply. One Kimi entry opens both plans; a new
key's Plan switches its address, words and key field in place, and a saved key keeps its own.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from ouroboros.composer_cognition import main_chat_choice
from ouroboros.kimi_code import BASE_URL as KIMI_URL
from ouroboros.kimi_payg import BASE_URL as KIMI_PAYG_URL
from ouroboros.provider_models import CONNECTIONS_KEY
from tests import test_main_connection_choice_browser as choice
from tests._model_choice_browser import _capsule_ready, _open_sheet
from tests.settings_browser_helpers import open_entry, open_settings, settings_page

pytestmark = [pytest.mark.ui_browser]
subscription_ui, role_ui, real_settings = choice.subscription_ui, choice.role_ui, choice.real_settings
SINGAPORE = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
FRANKFURT = "https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1"
KEY = "sk-qwen-synthetic"
MODEL_GUIDE = "https://www.kimi.com/code/docs/en/kimi-code/models.html"
KIMI_TERMS = "https://www.kimi.com/code/docs/en/kimi-code/community-guidelines.html"


def _frames(page, name, target=None):
    """What a desktop and a phone see, in both themes, with ``target`` in view; nothing spills sideways."""
    size = page.viewport_size
    theme = page.evaluate("document.documentElement.dataset.theme || ''")
    for label, viewport in (("desktop", {"width": 1189, "height": 789}), ("narrow", {"width": 390, "height": 844})):
        page.set_viewport_size(viewport)
        for shown in ("light", "dark"):
            page.evaluate("value => document.documentElement.dataset.theme = value", shown)
            if target is not None:
                target.scroll_into_view_if_needed()
            choice.roles.capture(page, f"{name}-{label}-{shown}")
            assert page.evaluate("document.body.scrollWidth - innerWidth") <= 1, f"{name} spills sideways at {viewport}"
    page.evaluate("value => document.documentElement.dataset.theme = value", theme)
    page.set_viewport_size(size)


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


def test_kimi_code_door_to_a_named_subscription_and_main(qwen_ui, monkeypatch):
    from playwright.sync_api import expect

    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import resolve_target

    ui = qwen_ui
    choice._seed(ui, {f'OUROBOROS_MODEL_{role}': 'openrouter::test/explicit'
                      for role in ('LIGHT', 'VISION', 'CONSCIOUSNESS')})
    page = choice._open(ui, "accounts")
    # Search, from the Settings home, finds the one Kimi entry by either plan's words, says where it lives and opens its page.
    open_settings(page, "")
    page.locator("#settings-search").fill("pay as you go")
    expect(page.locator('[data-settings-result="door:kimi"]')).to_be_visible()
    page.locator("#settings-search").fill("Kimi")
    found = page.locator('[data-settings-result="door:kimi"]')
    expect(page.locator('[data-settings-result^="door:kimi"]')).to_have_count(1)
    expect(found).to_contain_text("Accounts and keys › More providers")
    _frames(page, "kimi-code-search", found)
    found.click()
    expect(settings_page(page, "accounts/key/new/kimi-code")).to_be_visible()
    page.locator("#settings-search").fill("")
    accounts = open_settings(page, "accounts")
    more = accounts.locator("details").filter(has_text="More providers")
    if more.get_attribute("open") is None:
        more.locator("summary").click()
    door = more.locator('[data-open-path="accounts/key/new/kimi-code"]')
    expect(door).to_contain_text("Kimi")
    expect(door).to_contain_text("Membership or pay as you go")
    expect(more.locator('[data-open-path="accounts/key/new/kimi-payg"]')).to_have_count(0)
    _frames(page, "kimi-code-more-providers", door)
    door.click()
    editor = settings_page(page, "accounts/key/new/kimi-code")
    # The Plan strip heads the new key: Membership chosen; Pay as you go turns this page into a metered key and back,
    # dropping the key typed for the other plan.
    plan = editor.locator("[data-kimi-plan]")
    expect(plan.get_by_role("button", name="Membership")).to_have_attribute("aria-pressed", "true")
    editor.locator('[data-connection-field="api_key"]').fill("typed-for-membership")
    plan.get_by_role("button", name="Pay as you go").click()
    expect(plan.get_by_role("button", name="Pay as you go")).to_have_attribute("aria-pressed", "true")
    expect(plan.get_by_role("button", name="Pay as you go")).to_be_focused()
    expect(editor.locator('[data-connection-field="base_url"]')).to_have_value(KIMI_PAYG_URL)
    expect(editor.locator("[data-connection-label]")).to_have_value("Kimi Open Platform")
    expect(editor.locator('[data-connection-field="api_key"]')).to_have_value("")
    expect(editor.locator('.settings-page-lead')).to_contain_text('Connect your Kimi Open Platform API key')
    expect(editor).to_contain_text("Usage is billed per token")
    _frames(page, "kimi-plan-pay-as-you-go", plan)
    plan.get_by_role("button", name="Membership").click()
    expect(editor.locator('[data-connection-field="api_key"]')).to_have_value("")
    base = editor.locator('[data-connection-field="base_url"]')
    expect(base).to_have_value(KIMI_URL)
    expect(base).not_to_be_editable()
    expect(base).to_have_accessible_description('This is the fixed address for Kimi Code membership keys.')
    expect(editor.get_by_role("link", name="Kimi Code Console")).to_be_visible()
    expect(editor.locator('.settings-page-lead')).to_contain_text('Connect your Kimi Code membership key')
    expect(editor.locator(f'a[href="{MODEL_GUIDE}"]')).to_be_visible()
    expect(editor.get_by_role("link", name="official terms")).to_have_attribute("href", KIMI_TERMS)
    expect(editor.get_by_role("link", name="official terms")).to_have_css("font-weight", "600")  # the note's theme link style, not the browser's blue
    expect(editor).to_contain_text("personal interactive use only and exclude non-interactive automation")
    expect(editor).to_contain_text("with the first model chosen on this membership key")  # Test asks the first in the order its note states
    expect(editor).not_to_contain_text("billed per token")
    expect(editor.locator("[data-connection-test]")).to_have_count(0)  # no chosen model yet: saved first, then tested
    _frames(page, "kimi-code-membership-key", editor.get_by_role("link", name="official terms"))
    editor.locator("[data-editor-save]").click()
    expect(editor.locator("[data-editor-result]")).to_contain_text("Enter your Kimi Code membership key")
    editor.locator('[data-connection-field="api_key"]').fill("fixture-membership-key")
    editor.locator("[data-editor-save]").click()
    account_list = settings_page(page, "accounts")
    # A new key's name is its label's words and a suffix of its own, so no route left on an older key reaches it.
    listed = account_list.locator('[data-entry-id^="openai-compatible@kimi-code-"]')
    expect(listed).to_be_visible()
    expect(listed).to_contain_text("Kimi membership key")  # what pays, by any name
    expect(account_list.locator('[data-setting-row="OUROBOROS_CONNECTIONS"] .settings-card-title')).to_have_text('API and membership keys')  # paid APIs offered beside it are not titled as membership keys
    choice.roles.capture(page, "kimi-code-accounts")
    [stored] = choice._disk(ui)[CONNECTIONS_KEY]
    assert stored["profile"] == "kimi-code" and stored["base_url"] == KIMI_URL
    assert re.fullmatch(r"kimi-code-[a-z0-9]{6}", stored["name"]), stored["name"]
    kimi_source = f"openai-compatible@{stored['name']}"
    expect(listed).to_have_attribute("data-entry-id", kimi_source)
    assert not any(str(value).startswith("openai-compatible@kimi-code") for value in choice._disk(ui).values())

    key = open_entry(page, kimi_source)
    expect(key.locator("[data-kimi-plan]").get_by_role("button", name="Pay as you go")).to_be_disabled()  # a saved key keeps its plan
    expect(key.locator("[data-kimi-plan]")).to_contain_text("A saved key keeps its plan")
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("No model chosen")
    _frames(page, "kimi-code-saved-key", key.locator("[data-editor-result]"))
    assert ui["sends"] == []
    page = choice._open(ui, "models/role/main")
    choice._choose_main(page, source=f"api:{kimi_source}", model="k3.1-pro")
    choice._save(ui)
    assert choice._disk(ui)["OUROBOROS_MODEL"] == f"{kimi_source}::k3.1-pro"
    # Back on the saved key, Test sends: Main's model on the key's own profile, address and kept key reach the
    # probe, whose synthetic reply reads as success.
    probed, answer = [], {"ok": True}
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", lambda self, model, *, settings, **_: probed.append(
        (model, *(resolve_target(model, settings).get(f) for f in ("profile", "base_url", "api_key")))) or dict(answer))
    open_settings(page, "accounts")
    key = open_entry(page, kimi_source)
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("Works")
    expect(key.locator("[data-editor-result]")).not_to_contain_text("model tested")  # control: no model reported, none said
    sent = (f"{kimi_source}::k3.1-pro", "kimi-code", KIMI_URL, "fixture-membership-key")
    assert probed == [sent]
    answer["model"] = "k3.1-pro"
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("model tested: k3.1-pro")
    assert probed == [sent, sent]
    assert ui["sends"] == []
    choice.roles.capture(page, "kimi-code-saved-key-works")
    settings = open_settings(page, "models")
    main_meta = settings.locator('.models-main-meta')
    expect(main_meta).to_be_visible()
    expect(main_meta).to_contain_text('membership key')
    expect(settings).not_to_contain_text("personal interactive")  # the one notice stands on the key's card
    assert all(choice._disk(ui)[f'OUROBOROS_MODEL_{role}'] == 'openrouter::test/explicit'
               for role in ('LIGHT', 'VISION', 'CONSCIOUSNESS'))
    # Attached text and a laid-out box can both precede the first paint of the arriving pane (opacity: 0).
    expect(settings).not_to_have_attribute("data-settings-arrive", re.compile(r".+"))
    expect(settings).to_have_css("opacity", "1")
    if root := os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        frame = Path(root) / "kimi-code-main.png"
        frame.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=frame)
    # A composer-only membership choice answers that chat alone: Settings › Models keeps Main and its roles, with no warning.
    choice._seed(ui, {**choice._disk(ui), 'OUROBOROS_MODEL': 'openrouter::test/global',
                      'OUROBOROS_MAIN_CHAT_MODEL': f'{kimi_source}::k3.1-pro'})
    page = choice._open(ui, 'models')
    models = settings_page(page, 'models')
    expect(models.locator('.models-main-meta')).to_contain_text('OpenRouter')
    expect(models).not_to_contain_text("personal interactive")
    assert choice._disk(ui)['OUROBOROS_MODEL'] == 'openrouter::test/global'
    # The Main composer on that choice names the membership key, not an API price. The fixture's chat state gains
    # Main's route and the Main chat's saved choice, as the host states them (gateway/state.py).
    saved = choice._disk(ui)
    state = {"sha": "", "supervisor_ready": True, "active_chat_activities": [], "projects": [],
             "main_route": {"model": saved["OUROBOROS_MODEL"], "use_local": False},
             "main_chat": main_chat_choice(saved, withheld=True)}
    assert state["main_chat"]["model_choice"]["model"] == f"{kimi_source}::k3.1-pro"
    page.route("**/api/state", lambda route: route.fulfill(
        status=200, content_type="application/json", body=json.dumps(state)))
    page.goto(ui["url"] + "/")
    _capsule_ready(page, "#chat-model-mode")
    expect(page.locator("#chat-model-mode")).to_contain_text("k3.1-pro")  # its source is named once the sheet reads
    choice.roles.capture(page, "kimi-code-composer")
    _open_sheet(page, "#chat-model-mode")
    sheet = page.locator(".ui-popup.model-sheet")
    expect(sheet).to_contain_text("Kimi Code · membership key")
    _frames(page, "kimi-code-composer-sheet", sheet)
