"""Actual Settings renderer: a reviewer's delivery survives its page's Save and a reload, and through the real
settings gateway the Agents list reads passively, an unrelated row writes only its own key, a Reviewer mark
round-trips, and a choice of who reviews outlives both of the server's refusals."""
import json
from urllib.parse import urlparse

import pytest
from tests import test_subscription_role_routes_browser as roles
from tests.settings_browser_helpers import commit_row, open_settings, press_editor_save, settings_page

pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui


@pytest.mark.parametrize("width", [1360, 390])
def test_delivery_choice_saves_and_reloads(role_ui, width):
    ui = role_ui
    roles.configure_mixed(ui)
    roles.api_lane(ui, "openai")
    ui["page"].set_viewport_size({"width": width, "height": 900})
    row = roles.open_agent(ui, "direct", settled=True)
    page = ui["page"]
    delivery = row.locator('[data-subagent-field="delivery"]')
    assert delivery.input_value() == "packet"
    delivery.select_option("native")
    delivery.scroll_into_view_if_needed()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    roles.capture(page, f"reviewer-delivery-native-{width}")
    assert press_editor_save(page).startswith("Saved")
    saved = roles.saved_catalog(ui)["items"][1]
    assert saved["review_eligible"] is True and "delivery" not in saved, "native is the default delivery"
    # The page shows what is stored after its Save, and so does a fresh opening.
    assert row.locator('[data-subagent-field="delivery"]').input_value() == "native"
    delivery = roles.open_agent(ui, "direct", settled=True).locator('[data-subagent-field="delivery"]')
    assert delivery.input_value() == "native"
    delivery.select_option("packet")
    assert press_editor_save(page).startswith("Saved")
    assert roles.saved_catalog(ui)["items"][1]["delivery"] == "packet"


@pytest.mark.parametrize("width", [1360, 390])
def test_a_skill_too_large_for_its_packet_reviewer_leads_to_who_reviews(role_ui, width):
    """Its card says why it stays off; Open Agents shows the reviewers, whose page holds the delivery, and Back returns."""
    from playwright.sync_api import expect

    ui = role_ui
    roles.configure_mixed(ui)
    roles.api_lane(ui, "openai")
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": 900})
    skill = {"name": "big_skill", "description": "A skill with many files.", "type": "script", "source": "external", "enabled": False,
             "content_hash": "v2", "review_status": "pending", "executable_review": False, "review_gate": {"executable_review": False},
             "skill_review": {"current": {"lifecycle_status": "failed", "content_hash": "v2",
                                          "dispatch_refusal_code": "payload_too_large", "dispatch_refusal_settings": "agents"}}}
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": [skill], "live": {}}))
    page.goto(ui["url"] + "/#skills")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-skills', {detail: {skill: 'big_skill'}}))")
    card = page.locator('.skills-card[data-skill="big_skill"]')
    expect(card).to_contain_text("Too large for the reviewer")
    expect(card).to_contain_text("a reviewer set to “Packet” can’t open them itself")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    roles.capture(page, f"skill-too-large-for-packet-{width}")
    card.locator('[data-skill-action="open_reviewers"]').click()
    level = settings_page(page, "agents")
    expect(level.locator('[data-agents-filter="reviewers"]')).to_have_attribute("aria-pressed", "true")
    expect(level.locator('[data-entry-id="direct"]')).to_be_visible()
    roles.capture(page, f"skill-too-large-reviewers-{width}")
    page.go_back()
    expect(card.locator('[data-skill-action="open_reviewers"]')).to_be_focused()


@pytest.fixture
def settings_gateway(tmp_path, monkeypatch):
    """Real settings read/write and the review-pool read, isolated from runtime startup.
    A server error is a 500 response, as a served page would see it."""
    from types import SimpleNamespace
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as gateway
    from ouroboros.gateway import safety_settings

    data = tmp_path / "settings-data"
    data.mkdir()
    path = data / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", path)
    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()

    apply_settings_to_env = cfg.apply_settings_to_env

    def project(settings):
        environment = {}
        apply_settings_to_env(settings, environ=environment)
        for key, value in environment.items():
            monkeypatch.setenv(key, value)

    monkeypatch.setattr(gateway, "_apply_settings_to_env", project)
    # The owner checker transaction projects through the config module itself.
    monkeypatch.setattr(cfg, "apply_settings_to_env", lambda settings, environ=None: (
        project(settings) if environ is None else apply_settings_to_env(settings, environ=environ)))
    monkeypatch.setattr(gateway, "_start_supervisor_if_needed_for_request", lambda *a: False)
    monkeypatch.setattr(gateway, "_apply_settings_save_side_effects", lambda *a: [])
    monkeypatch.setattr(gateway, "_has_started_agent_tasks", lambda: False)
    app = Starlette(routes=[
        Route("/api/settings", gateway.api_settings_get, methods=["GET"]),
        Route("/api/settings", gateway.api_settings_post, methods=["POST"]),
        Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"]),
        Route("/api/review-pool", gateway.api_review_pool),
    ])
    app.state.drive_root = data
    app.state.repo_dir = tmp_path
    with TestClient(app, raise_server_exceptions=False) as client:
        yield SimpleNamespace(client=client, path=path, project=project, cfg=cfg)
    cfg.reset_runtime_mode_baseline_for_tests()


_OWNER_ROW = {"subagent_id": "owner-row", "recommended_use": "Owner work.",
              "route": {"kind": "api_model", "target_id": "openai-compatible::glm-5.3"}}


def _serve_through(ui, gateway, writes):
    def endpoint(route):
        path = urlparse(route.request.url).path
        if route.request.method == "POST":
            writes.append(route.request.post_data_json)
            response = gateway.client.post(path, json=route.request.post_data_json)
        else:
            response = gateway.client.get(path)
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    ui["page"].route("**/api/settings", endpoint)
    ui["page"].route("**/api/owner/safety-model", endpoint)
    ui["page"].route("**/api/review-pool", endpoint)
    # Keep discovery empty, and the generated proposal unavailable: the catalog on the
    # page is exactly the one the settings read showed.
    ui["fixture"]["status"].update(harnesses=[], profiles={}, model_sources=[])
    ui["fixture"]["catalog"].update(items=[], model_sources=[])
    ui["backend"]["preview_error"] = "No generated proposal in this test."


def _install(gateway, catalog=None):
    initial = {"OUROBOROS_RUNTIME_MODE": "advanced", "OUROBOROS_CONTEXT_MODE": "max",
               "OUROBOROS_MODEL": "openai-compatible::glm-5.3",
               "OPENAI_COMPATIBLE_BASE_URL": "https://llm.example/v1",
               "OPENAI_COMPATIBLE_API_KEY": "test-only-key"}
    if catalog is not None:
        initial["OUROBOROS_SUBAGENTS"] = json.dumps(catalog)
    gateway.path.write_text(json.dumps(initial), encoding="utf-8")
    gateway.project(gateway.cfg.load_settings())


def _stored(gateway):
    return json.loads(gateway.path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["fresh", "saved"])
def test_showing_the_list_is_passive_and_an_unrelated_row_writes_only_its_own_key(subscription_ui, settings_gateway, case):
    """The list shows a catalog saved before (no reviewer marked), or the unsaved candidate a fresh install is
    shown, whose factory review rows come marked (the read seam's never-configured cell). Showing it writes
    nothing; a row of the same page that is not the roster writes its one key, so the roster is neither authored
    nor judged by it (not even the saved catalog's empty pool), and no lanes key is written. The fresh catalog
    stays automatic (#1765); the saved one stays authored."""
    ui, gateway, writes = subscription_ui, settings_gateway, []
    _install(gateway, {"enabled": True, "items": [_OWNER_ROW]} if case == "saved" else None)
    shown = gateway.client.get("/api/settings").json()
    shown = (json.loads(shown["OUROBOROS_SUBAGENTS"]) if case == "saved"
             else shown["_meta"]["available_subagents"]["candidate"])
    marked = [row for row in shown["items"] if row.get("review_eligible")]
    if case == "saved":
        assert shown["items"] and not marked
    else:
        assert marked and all(row.get("minted_from") == "factory_default" for row in marked), marked
    before = gateway.path.read_bytes()
    _serve_through(ui, gateway, writes)
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    level = open_settings(page, "agents")
    level.locator("[data-entry-id]").first.wait_for(state="visible")
    assert [row.get_attribute("data-entry-id") for row in level.locator("[data-entry-id]").all()] == [
        row["subagent_id"] for row in shown["items"]]
    assert level.locator("[data-entry-id] .agent-chip", has_text="Reviewer").count() == len(marked)
    page.wait_for_function("marked => document.querySelector('#page-settings [data-review-pool-empty]')?.hidden === marked",
                           arg=bool(marked))
    assert gateway.path.read_bytes() == before and not writes, "both reads are passive"
    roles.capture(page, f"unrelated-save-{case}-before")
    level.locator("details[data-settings-fold] > summary").click()
    line = commit_row(page, "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", 4)
    assert line.startswith("Saved"), line
    assert writes == [{"OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 4}], "one key: the roster is not re-posted"
    stored = _stored(gateway)
    assert stored["OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"] == 4 and "OUROBOROS_REVIEWER_SLOTS" not in stored
    reread = gateway.client.get("/api/settings").json()
    assert reread["_meta"]["available_subagents"]["automatic"] is (case == "fresh")
    if case == "fresh":
        assert "OUROBOROS_SUBAGENTS" not in stored, "an unrelated row does not author the automatic catalog"
        catalog = reread["_meta"]["available_subagents"]["candidate"]
    else:
        catalog = json.loads(stored["OUROBOROS_SUBAGENTS"])
    assert [row["subagent_id"] for row in catalog["items"]] == [row["subagent_id"] for row in shown["items"]]


def test_a_marked_row_round_trips_through_the_real_gateway(subscription_ui, settings_gateway):
    """The Reviewer switch, the real save rules and the real pool read agree: the mark is written at once through
    the owner transaction, the pool lists the row, and its page states the review cost it can know."""
    from playwright.sync_api import expect

    ui, gateway, writes = subscription_ui, settings_gateway, []
    _install(gateway, {"enabled": True, "items": [_OWNER_ROW]})
    _serve_through(ui, gateway, writes)
    row = roles.open_agent(ui, "owner-row")
    page = ui["page"]
    row.locator('.agent-use:has([data-subagent-field="review_eligible"]) .ui-switch').click()
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-subagent-field="review_eligible"]');
        return input && input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    assert len(writes) == 1 and list(writes[0]["settings"]) == ["OUROBOROS_SUBAGENTS"], "one owner transaction, the roster alone"
    assert json.loads(_stored(gateway)["OUROBOROS_SUBAGENTS"])["items"][0]["review_eligible"] is True
    pool = gateway.client.get("/api/review-pool").json()
    assert [entry["subagent_id"] for entry in pool["pool"]] == ["owner-row"] and not pool["config_error"]
    facts = settings_page(page, "agents/owner-row").locator("[data-subagent-review-facts]")
    # The write's own re-read repaints the page before its pool read lands.
    expect(facts, "a custom endpoint has no known tariff; unknown is never zero").to_have_text("cost unknown")
    expect(settings_page(page, "agents/owner-row").locator("[data-subagent-delivery-cost]")).to_have_text("cost unknown")
    open_settings(page, "agents")
    # A chip's words and count as read (flex items: innerText breaks the line between them).
    assert " ".join(settings_page(page, "agents").locator('[data-agents-filter="reviewers"]').inner_text().split()) == "Reviewers 1"
    roles.capture(page, "reviewer-real-gateway-marked")


def test_a_choice_of_who_reviews_outlives_both_refusals_of_the_real_gateway(subscription_ui, settings_gateway):
    """Taking the last reviewer out is refused and asked about: No leaves the choice as it was made, Yes sends the same
    body with the flag. A list another device saved between this page's read and its write is refused too: the choice
    stays, over that list, and the next Save adds its mark there, with the gateway's own warning of a pool that reads
    packets alone. No agent is switched on or off by any of it."""
    from playwright.sync_api import expect

    ui, gateway, writes = subscription_ui, settings_gateway, []
    key, door = "OUROBOROS_SUBAGENTS", "**/api/owner/safety-model"
    second, off = ({**_OWNER_ROW, "subagent_id": name, "route": {"kind": "api_model", "target_id": f"openai-compatible::{name}"}}
                   for name in ("second-row", "off-row"))
    _install(gateway, {"enabled": True, "items": [{**_OWNER_ROW, "review_eligible": True}, {**second, "delivery": "packet"},
                                                  {**off, "enabled": False}]})
    _serve_through(ui, gateway, writes)
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    level = open_settings(page, "agents")
    save, result = level.locator('[data-subagent-field="reviewers-save"]'), level.locator("[data-reviewers-result]")
    said, dialog = level.locator("[data-reviewers-said]"), page.locator(".confirm-dialog")

    def stored():
        return {row["subagent_id"]: row for row in json.loads(_stored(gateway)[key])["items"]}

    def reviewing():
        return [row["subagent_id"] for row in gateway.client.get("/api/review-pool").json()["pool"]]

    def answered(status):
        """Press Save and return what the real server answered it."""
        with page.expect_response(door) as answer:
            save.click()
        assert answer.value.status == status, answer.value.text()
        return answer.value.json()

    before, installed = stored(), gateway.path.read_bytes()
    level.locator('[data-agents-filter="reviewers"]').click()
    level.locator('[data-subagent-field="reviewers-edit"]').click()
    level.locator('[data-entry-id="owner-row"]').click()
    for answer in ("cancel", "ok"):
        assert answered(400)["code"] == "empty_review_pool" and gateway.path.read_bytes() == installed
        dialog.locator(f"[data-confirm-{answer}]").click()
        if answer == "cancel":
            expect(save).to_be_enabled()
            expect(level.locator(".agents-choice .ui-status"), "nobody is chosen: the main model alone").to_be_visible()
            expect(said).to_be_hidden()
            assert len(writes) == 1 and not level.locator('[data-entry-id="owner-row"] input').is_checked()
    expect(result).to_have_text("Saved · applies to new tasks")
    assert writes[1] == writes[0] and writes[2:] == [{**writes[0], "allow_empty_review_pool": True}]
    assert stored() == {**before, "owner-row": {field: value for field, value in before["owner-row"].items() if field != "review_eligible"}}
    assert reviewing() == [] and level.locator("[data-entry-id]").count() == 0
    expect(said).to_have_text("No agent reviews now, so the main model reviews alone: one model, no second opinion")

    def another_device(route):
        """A save of another device that lands after this page's read and before its write."""
        shown = gateway.client.get("/api/settings").json()
        roster = json.loads(shown[key])
        roster["items"][0]["recommended_use"] = "Rewritten on another device."
        elsewhere.append(gateway.client.post("/api/owner/safety-model", json={
            "settings": {key: roster}, "if_unchanged": {key: shown["_meta"]["tokens"][key]}, "allow_empty_review_pool": True}))
        route.fallback()

    elsewhere = []
    page.route(door, another_device, times=1)
    level.locator('[data-subagent-field="reviewers-edit"]').click()
    level.locator('[data-entry-id="second-row"]').click()
    assert answered(409)["code"] == "settings_changed_elsewhere" and elsewhere[0].status_code == 200, elsewhere[0].text
    expect(result).to_have_text("Not saved. Settings changed elsewhere. Your draft is still here.")
    expect(level.locator('[data-entry-id="owner-row"] .agents-head-use')).to_have_text("Rewritten on another device.")
    assert level.locator('[data-entry-id="second-row"] input').is_checked() and "review_eligible" not in stored()["second-row"]
    roles.capture(page, "reviewers-choice-real-gateway-refused")
    warnings = answered(200).get("warnings")
    assert warnings, "a Packet row is the only reviewer left: the gateway says what such a pool cannot answer"
    expect(result).to_have_text(f"Saved · applies to new tasks. {' '.join(warnings)}")
    expect(result).to_have_attribute("data-tone", "warn")
    expect(said).to_have_text("1 of 1 enabled for review")
    after = stored()
    assert after["owner-row"]["recommended_use"] == "Rewritten on another device." and reviewing() == ["second-row"]
    assert {name: row.get("enabled", True) for name, row in after.items()} == {
        name: row.get("enabled", True) for name, row in before.items()}
    assert len(writes) == 5 and "allow_empty_review_pool" not in writes[4], "a Save refused for a newer list is not sent again by itself"
