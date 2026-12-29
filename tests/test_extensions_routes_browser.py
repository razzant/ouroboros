"""Extensions as a page of Settings, at a desk width and a phone width (docs/DESIGN.md §10 "A section with pages",
"Settings"; web/modules/settings.js, section_levels.js, settings_pages.js).

The routes the owner takes, on the real modules: the list's one row and the names it answers to (Skills, Tools, MCP
servers); an old address, a search result or a room's button, which opens its page over the pages it belongs to; Back,
Escape and the browser's Back, one page at a time, to the control that opened it, also after the window changed its
width; a page put away with the window and shown again by the icon as it was left, its revealed credential put away; a
form left for another page and found again with its words; and a form's read that lands after the owner left, which draws
nothing until the form is shown again.

Settings' levels, Escape, browser Back and field commits: tests/test_settings_shell_browser.py; Settings' home and
search: tests/test_settings_home_browser.py; a covered or hidden form's late read in isolation:
web/tests/settings_skill_list.test.js and web/tests/settings_tools_models.test.js; the levels themselves:
web/tests/extensions_section.test.js."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._room_browser_shared import _nav
from tests._skills_page_harness import open_rows, read_again
from tests.settings_browser_helpers import HOME, SETTINGS, open_settings, search_settings, settings_page, top_path
from tests.settings_section_helpers import EXTENSIONS_ROW, extensions_door as _row, header_back, lead_name
from tests.ui_way_out import assert_shared_close

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

LAST_PAGE = "() => localStorage.getItem('ouroboros.settings.last-page')"
SECRET = "Bearer synthetic-extensions-route-0001"
SKILLS = {"skills": [dict(name="gate_skill", description="An installed skill with a form.", enabled=True, loaded=True,
                          live_loaded=True, type="extension", review_status="clean", review_gate={"executable_review": True},
                          source="self_authored")],
          "live": {"settings_sections": [dict(skill="gate_skill", section_id="config", key="gate_skill:config",
              title="Gate skill settings", render={"components": [{"type": "form", "id": "form", "route": "settings",
                  "submit_label": "Save", "fields": [{"name": "address", "label": "Address", "type": "text"}]}]})]}}
SERVER = dict(id="docs", name="Docs", enabled=True, transport="streamable_http", url="https://docs.example.test/mcp",
              auth_header="Authorization", auth_token="Bearer ...", auth_configured=True)
SIZES = [(1360, 900), (390, 844)]


def _goes(page, method):
    """One step back, by the header's Back, Escape or the browser's own Back."""
    if method == "button":
        header_back(page).click()
    elif method == "escape":
        page.keyboard.press("Escape")
    else:
        page.wait_for_function("() => window.__ouroLayers.historyArmed()")
        page.go_back()


def _page(ui, width, height):
    """A page of the app with one MCP server whose credential is saved, one installed skill with a form, and the
    server's saved credential answered by Show."""
    ui["settings"]["MCP_ENABLED"] = True
    ui["settings"]["MCP_SERVERS"] = [dict(SERVER)]
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    status = {"sdk_available": True, "enabled": True, "servers": [{"id": "docs", "enabled": True, "tool_count": 2,
              "listed_at": datetime.now(timezone.utc).isoformat(), "tools": []}]}
    page.route("**/api/mcp/status", lambda route: route.fulfill(json=status))
    page.route("**/api/extensions", lambda route: route.fulfill(json=SKILLS))
    reveals = []

    def reveal(route):
        reveals.append(route.request.post_data_json)
        route.fulfill(json={"value": SECRET})

    page.route("**/api/settings/secret", reveal)
    return page, reveals


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_extensions_is_a_page_of_settings_by_every_name_and_address_it_had(subscription_ui, width, height):
    ui = subscription_ui
    page, _reveals = _page(ui, width, height)
    wide = width >= 720
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")
    # Settings' own landing: Models the first time beside the list.
    if wide:
        settings_page(page, "models").wait_for(state="visible")
    assert top_path(page) == ("models" if wide else "")

    # One row, found by the names the Skills and Tools rows had; a row of a page deep in it says the way there.
    for words in ("Skills", "Tools", "MCP servers"):
        assert "home:skills" in search_settings(page, words), words
    assert "MCP_ENABLED" in search_settings(page, "Use MCP servers")
    where = page.locator(f'{HOME} [data-settings-result="MCP_ENABLED"] [data-settings-answer]').inner_text().strip()
    assert where == "Extensions › MCP servers"
    search_settings(page, "")
    row = page.locator(EXTENSIONS_ROW)
    assert row.locator(".settings-door-title").inner_text().strip() == "Extensions"

    # The row opens its page in the pane beside the list, which marks it; alone on a phone, with Back where ☰ stood. No
    # other place is shown for it.
    page.evaluate("""() => {
        window.testPageLandings = [];
        window.addEventListener('ouro:page-shown', ({detail}) => window.testPageLandings.push(detail.page));
    }""")
    row.click()
    settings_page(page, "extensions").wait_for(state="visible")
    assert (top_path(page), lead_name(page)) == ("extensions", "Extensions")
    setup_browser.capture(page, f"extensions-from-settings-{width}x{height}")
    if wide:
        assert row.get_attribute("aria-current") == "page" and header_back(page).count() == 0
    else:
        assert header_back(page).get_attribute("aria-label") == "Back to Settings"
        header_back(page).click()
        page.wait_for_function("() => document.activeElement?.dataset.settingsOpen === 'extensions'")
        assert top_path(page) == ""
    assert page.evaluate("window.testPageLandings") == []

    # An old address, here a search result on MCP servers: its page at its row, over Extensions, where its Back leads.
    search_settings(page, "Use MCP servers")
    page.locator(f'{HOME} [data-settings-result="MCP_ENABLED"]').click()
    servers = settings_page(page, "tools")
    servers.locator('[data-setting-row="MCP_ENABLED"]').wait_for(state="visible")
    page.wait_for_function("() => document.activeElement?.closest('[data-setting-row]')?.dataset.settingRow === 'MCP_ENABLED'")
    assert lead_name(page) == "MCP servers"
    assert header_back(page).get_attribute("aria-label") == "Back to Extensions"
    header_back(page).click()
    settings_page(page, "extensions").wait_for(state="visible")
    assert top_path(page) == "extensions"
    if not wide:
        header_back(page).click()
    search_settings(page, "")
    row.click()

    # The two old Tools links diverge at their rows; each Back returns to the page they were asked from.
    for key, path in [("OUROBOROS_TOOL_TIMEOUT_SEC", "computer/advanced"), ("MCP_TOOL_TIMEOUT_SEC", "tools")]:
        settings_page(page, "extensions").focus()
        assert page.evaluate("row => window.__ouroSettings.open('tools', {row})", key)
        field = settings_page(page, path).locator(f'[data-setting-row="{key}"]')
        field.wait_for(state="visible")
        page.wait_for_function("key => document.activeElement?.closest('[data-setting-row]')?.dataset.settingRow === key", arg=key)
        assert header_back(page).get_attribute("aria-label") == "Back to Settings › Extensions"
        header_back(page).click()
        settings_page(page, "extensions").wait_for(state="visible")

    # A server's head opens its page over MCP servers, and each Back returns to the control that was pressed.
    _row(page, "tools").click()
    head = settings_page(page, "tools").locator('[data-entry-id="docs"] [data-entry-open]')
    head.focus()
    page.keyboard.press("Enter")
    server = settings_page(page, "tools/docs")
    server.locator("[data-mcp-card]").wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to MCP servers"
    assert page.locator(f'{SETTINGS} [data-settings-page^="tools/"]').count() == 1
    header_back(page).click()
    server.wait_for(state="detached")
    page.wait_for_function("() => document.activeElement?.closest('[data-entry-id]')?.dataset.entryId === 'docs'")
    header_back(page).click()
    page.wait_for_function("() => document.activeElement?.dataset.extensionsOpen === 'tools'")
    # What a reload lands on is a page of Settings' own, never one of Extensions.
    assert page.evaluate(LAST_PAGE) == "computer"

    # From Main (a place's Connect does the same): the window over Main, whose own × is the way back; inside it the page's
    # Back leads to the service the server is of.
    _nav(page, "chat")
    assert page.evaluate("() => window.__ouroSettings.open('tools/docs')") is not False
    server = settings_page(page, "tools/docs")
    server.locator("[data-mcp-card]").wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to Docs"
    assert page.locator(f"{SETTINGS} [data-shell-back]:visible").count() == 1

    # An explicit request (the dictation chooser, a place's connector) opens its page over whatever Settings was left on.
    _nav(page, "chat")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-skills', { detail: { skill: 'gate_skill' } }))")
    page.locator('.skills-card[data-skill="gate_skill"]').wait_for(state="visible")
    assert top_path(page) == "extensions/skills"
    assert row.get_attribute("aria-current") == "page"
    assert header_back(page).get_attribute("aria-label") == "Back to Extensions"
    page.close()


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_publish_one_returns_to_the_pressed_sources_door(subscription_ui, width, height):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, width, height)
    page.route("**/api/skill-sources", lambda route: route.fulfill(json={"sources": []}))
    page.route("**/api/skill-catalog", lambda route: route.fulfill(json={"items": [], "sources": []}))
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/sources").click()
    door = page.get_by_role("button", name="Publish one to share it", exact=True)
    original = door.element_handle()
    door.click()  # WebKit does not necessarily focus a pointer-pressed button.
    expect(page.locator("#skills-installed-search"), "the field says what is looked for").to_have_value("Made here")
    expect(page.locator("#skills-pane-installed")).to_be_visible()
    expect(header_back(page)).to_have_attribute("aria-label", "Back to Sources")
    with page.expect_response("**/api/skill-sources"):
        header_back(page).click()
    expect(door).to_be_focused()
    assert original.evaluate("el => el.isConnected && el === document.activeElement")
    assert top_path(page) == "extensions/sources"
    page.close()


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_empty_skills_browse_link_returns_to_pressed_button(subscription_ui, width, height):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, width, height)
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": []}))
    page.route("**/api/skill-sources", lambda route: route.fulfill(json={"sources": []}))
    page.route("**/api/skill-catalog", lambda route: route.fulfill(json={"items": [], "sources": []}))
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/skills").click()
    button = page.get_by_role("button", name="Browse skills", exact=True)
    button.click()
    expect(page.locator("#skills-pane-browse")).to_be_visible()
    expect(header_back(page)).to_have_attribute("aria-label", "Back to Skills")
    header_back(page).click()
    expect(button).to_be_focused()
    header_back(page).click()
    expect(_row(page, "extensions/skills")).to_be_focused()
    _row(page, "extensions/browse").click()
    expect(page.locator("#skills-pane-browse")).to_be_visible()
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null"), "a page over a page is a level, not a jump"
    page.close()


@pytest.mark.parametrize("door", ["card", "sheet", "read-more"])
def test_browse_open_installed_returns_to_its_origin(subscription_ui, door):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, 1360, 900)
    listing = deepcopy(SKILLS)
    listing["skills"][0].update(enabled=False, review_status="pending", review_gate="pending")
    source = {"id": "fixture", "name": "Fixture catalog", "kind": "git", "trust": "review", "confirmed": True}
    item = {"id": "fixture/gate_skill", "name": "gate_skill", "title": "Gate skill", "source_id": source["id"],
            "description": "Long fixture description. " * 32}
    page.route("**/api/extensions", lambda route: route.fulfill(json=listing))
    page.route("**/api/skill-sources", lambda route: route.fulfill(json={"sources": [source]}))
    page.route("**/api/skill-catalog", lambda route: route.fulfill(json={"items": [item], "sources": [source]}))
    page.route("**/api/skill-catalog/item/fixture/gate_skill", lambda route: route.fulfill(json={"about": "A fixture skill."}))
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/browse").click()
    card = page.locator('#skills-pane-browse .marketplace-card[data-item="fixture/gate_skill"]')
    dialog = page.locator("dialog.skills-detail-sheet")
    if door != "card":
        opener = card.locator(".skills-read-more" if door == "read-more" else ".skills-card-name")
        opener.click()
        dialog.locator('[data-sheet-action="installed"]').click()
        expect(dialog).to_have_count(0)
    else:
        opener = card.locator('[data-browse-action="installed"]')
        opener.click()
    expect(page.locator('.skills-installed-card[data-skill="gate_skill"]:not([data-folded]) .skills-card-name'), "its card, open").to_be_focused()
    expect(page.locator("#skills-installed-search"), "and nothing looked for in its name").to_have_value("")
    expect(header_back(page)).to_have_attribute("aria-label", "Back to Browse")
    item["description"] += "A changed catalog description."
    header_back(page).click()
    expect(card.locator('.skills-card-purpose')).to_contain_text("A changed catalog description.")
    expect(opener).to_be_focused()
    page.close()


@pytest.mark.parametrize("door", ["card", "read-more"])
def test_browse_widgets_closes_sheet_and_returns_to_its_origin(subscription_ui, door):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, 1360, 900)
    tab = {"skill": "gate_skill", "tab_id": "radar", "title": "Fixture radar", "render": {
        "kind": "declarative", "schema_version": 1, "components": [{"type": "metric", "label": "Count", "value": "42"}]}}
    listing = deepcopy(SKILLS)
    listing["skills"][0]["review_status"] = "clean"
    listing["live"]["ui_tabs"] = [tab]
    source = {"id": "fixture", "name": "Fixture catalog", "kind": "git", "trust": "review", "confirmed": True}
    item = {"id": "fixture/gate_skill", "name": "gate_skill", "title": "Gate skill", "source_id": source["id"],
            "description": "Long fixture description. " * 32}
    page.route("**/api/extensions", lambda route: route.fulfill(json=listing))
    page.route("**/api/widgets", lambda route: route.fulfill(json={"ui_tabs": [tab]}))
    page.route("**/api/skill-sources", lambda route: route.fulfill(json={"sources": [source]}))
    page.route("**/api/skill-catalog", lambda route: route.fulfill(json={"items": [item], "sources": [source]}))
    page.route("**/api/skill-catalog/item/fixture/gate_skill", lambda route: route.fulfill(json={"about": "A fixture skill."}))
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/browse").click()
    card = page.locator('#skills-pane-browse .marketplace-card[data-item="fixture/gate_skill"]')
    dialog = page.locator("dialog.skills-detail-sheet")
    if door == "card":
        opener = card.locator('[data-browse-action="widgets"]')
        opener.click()
    else:
        opener = card.locator('.skills-read-more')
        opener.click()
        dialog.locator('[data-sheet-action="widgets"]').press("Enter")
    expect(dialog).to_have_count(0)
    expect(page.locator('#page-widgets.active [data-widget-key="gate_skill:radar"]')).to_be_visible()
    # Widgets is the place on screen now: the one Back is in its header, not in the section's it left.
    back = page.locator("#page-widgets.active > .app-page-header [data-shell-back]")
    expect(back).to_have_attribute("aria-label", "Back to Settings › Extensions › Browse")
    item["description"] += "A changed catalog description."
    back.click()
    expect(card.locator('.skills-card-purpose')).to_contain_text("A changed catalog description.")
    expect(opener).to_be_focused()
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null"), "one ordinary shell return"
    page.close()


def test_sources_asked_for_by_its_address_uses_one_read_for_its_row_and_its_list(subscription_ui):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, 1360, 900)
    first = {"id": "fixture", "name": "Fixture catalog", "kind": "git", "trust": "review", "confirmed": True}
    reads = []

    def listing(route):
        reads.append(route.request.url)
        route.fulfill(json={"sources": [first]} if len(reads) == 1 else {"error": "Unexpected second read"},
                      status=200 if len(reads) == 1 else 503)

    page.route("**/api/skill-sources", listing)
    page.route("**/api/skill-catalog", lambda route: route.fulfill(json={"items": [], "sources": []}))
    page.goto(subscription_ui["url"])
    page.wait_for_function("() => Boolean(window.__ouroSettings)")
    assert page.evaluate("() => window.__ouroSettings.open('sources')") is not False
    expect(_row(page, "extensions/browse").locator(".connection-fact")).to_have_text("1 source")
    expect(page.locator("#skills-pane-sources .skills-sources-id")).to_contain_text("1 source connected")
    expect(page.locator('#skills-pane-sources [data-source-row="fixture"]')).to_be_visible()
    assert len(reads) == 1
    page.close()


def test_leaving_the_servers_closes_their_import(subscription_ui):
    page, _ = _page(subscription_ui, 1360, 900)
    page.goto(subscription_ui["url"] + "/#skills")
    servers = open_settings(page, "tools")
    servers.locator("[data-settings-fold] > summary").click()
    servers.locator('[data-tools-action="tools:import"]').click()
    dialog = page.get_by_role("dialog", name="Import mcp.json")
    assert_shared_close(dialog, ".ui-modal-head [data-mcp-import-cancel]", "Close")  # its head's way out (#4373 item 7)
    dialog.locator("textarea").fill('{"mcpServers": {}}')
    open_settings(page, "models")
    dialog.wait_for(state="detached")
    page.close()


@pytest.mark.parametrize("answer", ["found", "absent", "failed", "left"])
def test_direct_skill_request_uses_a_fresh_listing_once(subscription_ui, answer):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, 1360, 900)
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/skills").click()
    page.locator('.skills-card[data-skill="gate_skill"]').wait_for()
    page.wait_for_load_state("networkidle")
    search = page.locator("#skills-installed-search")
    search.fill("unrelated")
    fresh = {**SKILLS, "skills": [*SKILLS["skills"], dict(SKILLS["skills"][0], name="new_skill")]}
    card = page.locator('.skills-card[data-skill="new_skill"]')
    held = []
    route_pattern = "**/api/extensions"

    def hold(route):
        held.append(route)
        page.evaluate("count => window.heldSkillReads = count", len(held))

    page.route(route_pattern, hold)
    read_again(page)
    page.wait_for_function("() => window.heldSkillReads === 1")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-skills', {detail: {skill: 'new_skill'}}))")
    held[0].fulfill(json=SKILLS)  # This read started before the direct request.
    page.wait_for_function("() => window.heldSkillReads === 2")
    if answer == "left":
        _nav(page, "chat")
    held[1].fulfill(json=SKILLS if answer == "absent" else fresh, status=503 if answer == "failed" else 200)
    page.wait_for_load_state("networkidle")
    assert len(held) == 2
    if answer == "found":
        expect(card).to_be_in_viewport()
        expect(card, "it is shown whole, not as a row").not_to_have_attribute("data-folded", "")
        expect(search, "the search that hid it is over, and is not another one").to_have_value("")
    else:
        # A later ordinary listing now includes the card. It must respect the search the owner left.
        page.route(route_pattern, lambda route: route.fulfill(json=fresh))
        if answer == "left":
            _nav(page, "settings")
        else:
            read_again(page)
        expect(card).to_have_count(1)
        expect(card).to_be_hidden()
        expect(search).to_have_value("unrelated")
    page.close()


@pytest.mark.parametrize("start_width,end_width", [(390, 1087), (1440, 390)], ids=["phone-to-desk", "desk-to-phone"])
@pytest.mark.parametrize("method", ["button", "escape", "browser-back"])
def test_the_way_back_through_extensions_survives_a_layout_change(subscription_ui, start_width, end_width, method):
    page, _reveals = _page(subscription_ui, start_width, 844)
    page.goto(subscription_ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")
    if start_width == 1440:
        settings_page(page, "models").wait_for(state="visible")
    page.locator(EXTENSIONS_ROW).click()
    _row(page, "extensions/skills").click()
    settings_page(page, "extensions/skills").wait_for(state="visible")
    page.set_viewport_size({"width": end_width, "height": 844})
    # Wait for the actual responsive landing, not a fixed delay or just the viewport dimensions.
    page.locator(HOME).wait_for(state="visible" if end_width == 1087 else "hidden")
    # The level over Extensions keeps its Back in either layout; Extensions has one where the list is not beside it.
    for name in ["extensions", ""] if end_width == 390 else ["extensions"]:
        back = page.locator(f"{SETTINGS} [data-shell-back]:visible")
        assert back.count() == 1
        assert back.get_attribute("aria-label") == ("Back to Extensions" if name else "Back to Settings")
        _goes(page, method)
        settings_page(page, name).wait_for(state="visible")
        assert top_path(page) == name
    # Each step gave the keyboard back to the row it had been pressed on.
    page.wait_for_function("at => (document.activeElement?.dataset.extensionsOpen || document.activeElement?.dataset.settingsOpen) === at",
                           arg="extensions" if end_width == 390 else "extensions/skills")
    assert header_back(page).count() == 0 or end_width == 390
    assert page.url.startswith(subscription_ui["url"]), "Back must not leave the app for about:blank"
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null")
    page.close()


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
@pytest.mark.parametrize("method", ["button", "escape", "browser-back"])
def test_voice_skill_return_restores_the_pressed_door(subscription_ui, monkeypatch, width, height, method):
    from tests import test_live_conversation_browser as calls

    page, _ = calls.open_call_ui(subscription_ui, monkeypatch, width=width, scheme="dark")
    voice = open_settings(page, "voice")
    door = voice.locator('[data-setting-row="voice:skill:live_conversation"]')
    door.wait_for(state="visible")
    # No preparatory focus(): pointer presses in WebKit do not focus buttons.
    door.click()
    page.locator(f'{SETTINGS} [data-extension-settings-form][data-skill="live_conversation"]').wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to Voice and calls"
    _goes(page, method)
    voice.wait_for(state="visible")
    page.wait_for_function("() => document.activeElement?.dataset.settingRow === 'voice:skill:live_conversation'")
    page.close()


@pytest.mark.parametrize("start_width,end_width", [(390, 1087), (1440, 390)], ids=["phone-to-desk", "desk-to-phone"])
@pytest.mark.parametrize("method", ["button", "escape", "browser-back"])
def test_accounts_return_to_skill_survives_layout_change(subscription_ui, start_width, end_width, method):
    page, _reveals = _page(subscription_ui, start_width, 844)
    listing = {"skills": [dict(SKILLS["skills"][0],
        grants={"requested_keys": ["WEATHER_TOKEN"], "granted_keys": ["WEATHER_TOKEN"], "ready": True},
        secret_config={"fields": [{"key": "WEATHER_TOKEN", "state": "missing"}]})], "live": SKILLS["live"]}
    page.route("**/api/extensions", lambda route: route.fulfill(json=listing))
    page.goto(subscription_ui["url"] + "/#skills")
    _row(page, "extensions/skills").click()
    card = page.locator('.skills-card[data-skill="gate_skill"]')
    card.wait_for(state="visible")
    open_rows(page, "gate_skill")
    opener = card.locator('[data-skill-action="open_secrets"]')
    original = opener.element_handle()
    opener.click()
    settings_page(page, "accounts").wait_for(state="visible")
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null"), "Accounts lies over Skills: a level, not a jump"
    # Separate the return from the refresh it starts. A real changed description must paint without
    # replacing the unchanged action that just regained focus.
    renewed = {**listing, "skills": [{**listing["skills"][0], "description": "Updated after returning to Skills."}]}
    held = []
    hold = True

    def read_listing(route):
        if hold:
            held.append(route)
        else:
            route.fulfill(json=renewed)

    page.route("**/api/extensions", read_listing)
    assert header_back(page).get_attribute("aria-label") == "Back to Skills"
    page.set_viewport_size({"width": end_width, "height": 844})
    page.locator(HOME).wait_for(state="visible" if end_width == 1087 else "hidden")
    assert top_path(page) == "accounts"
    assert header_back(page).get_attribute("aria-label") == "Back to Skills"
    with page.expect_request(lambda req: req.method == "GET" and req.url.endswith("/api/extensions")):
        _goes(page, method)
    settings_page(page, "extensions/skills").wait_for(state="visible")
    card.wait_for(state="visible")
    page.wait_for_function("el => el === document.activeElement", arg=original)
    assert held
    hold = False
    for route in held:
        route.fulfill(json=renewed)
    card.get_by_text(renewed["skills"][0]["description"], exact=True).wait_for()
    assert original.evaluate("el => el.isConnected && el === document.activeElement")
    assert page.url.startswith(subscription_ui["url"]), "Back must not leave the app for about:blank"
    assert header_back(page).get_attribute("aria-label") == "Back to Extensions", "one step took the one page"
    page.close()


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_a_revealed_secret_is_put_away_and_a_late_form_read_draws_nothing_while_hidden(subscription_ui, width, height):
    ui = subscription_ui
    page, reveals = _page(ui, width, height)
    values = {"address": "first"}
    held, hold = [], {"on": False}

    def form_values(route):
        if route.request.method != "GET":
            route.fallback()
        elif hold["on"]:
            held.append(route)
        else:
            route.fulfill(json=dict(values))

    page.route("**/api/extensions/gate_skill/settings", form_values)
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")

    # A server's revealed credential is put away when the owner leaves Settings; its page stays open.
    server = open_settings(page, "tools/docs")
    card = server.locator("[data-mcp-card]")
    card.locator("[data-mcp-more] > summary").click()
    card.locator("[data-mcp-header-toggle]").first.click()
    revealed = card.locator(".settings-secret-value").first
    revealed.wait_for(state="visible")
    assert revealed.inner_text() == SECRET and reveals[-1] == {"mcp_server_id": "docs"}
    _nav(page, "chat")
    _nav(page, "settings")
    server.wait_for(state="visible")
    assert SECRET not in page.locator(SETTINGS).evaluate("el => el.textContent"), "a revealed secret outlived the place"

    # Local Back puts a dirty form aside. Its typed value survives and its Show state ends.
    name = card.locator('[data-mcp-field="name"]')
    name.fill("My draft")
    card.locator("[data-mcp-header-toggle]").first.click()
    revealed.wait_for(state="visible")
    header_back(page).click()
    server = open_settings(page, "tools/docs")
    assert name.input_value() == "My draft"
    assert revealed.is_hidden()

    # A skill's form: a read on its way when the owner leaves draws nothing into the hidden form; shown again, the
    # form is read and drawn.
    form = open_settings(page, "skill/gate_skill").locator("[data-extension-settings-form]")
    form.wait_for(state="visible")
    field = form.locator('[name="address"]')
    assert field.input_value() == "first"
    hold["on"] = True
    values["address"] = "second"
    with page.expect_request(lambda request: request.url.endswith("/api/extensions/gate_skill/settings")):
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:skill-lifecycle', "
                      "{ detail: { action: 'review', name: 'gate_skill' } }))")
    _nav(page, "chat")
    held.pop().fulfill(json=dict(values))
    page.wait_for_timeout(300)  # the late answer has been taken in
    assert field.input_value() == "first", "a read that landed after the owner left drew into the hidden form"
    hold["on"] = False
    _nav(page, "settings")
    page.wait_for_function("() => document.querySelector('#page-settings [data-extension-settings-form] [name=\"address\"]')"
                           "?.value === 'second'")
    page.close()


@pytest.mark.parametrize("edited", ["settings", "notes"], ids=["same-form", "sibling-form"])
def test_skill_save_preserves_edits_until_their_own_save(subscription_ui, edited):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, 1360, 900)
    listing = deepcopy(SKILLS)
    components = listing["live"]["settings_sections"][0]["render"]["components"]
    components.append({**components[0], "id": "notes", "route": "notes"})
    page.route("**/api/extensions", lambda route: route.fulfill(json=listing))
    stored = {"settings": "initial setting", "notes": "initial notes"}
    writes, held = [], []

    def form_route(route):
        key = route.request.url.rsplit("/", 1)[-1]
        if route.request.method == "POST":
            stored[key] = route.request.post_data_json["address"]
            writes.append((key, stored[key]))
            if len(writes) == 1:
                held.append(route)
                return
        route.fulfill(json={"address": stored[key]})

    for key in stored:
        page.route(f"**/api/extensions/gate_skill/{key}", form_route)
    page.goto(subscription_ui["url"] + "/#skills")
    editor = open_settings(page, "skill/gate_skill")
    first = editor.locator('form[data-route="settings"]')
    draft = editor.locator(f'form[data-route="{edited}"]')
    first.locator("input").fill("sent")
    with page.expect_request(lambda req: req.method == "POST" and req.url.endswith("/gate_skill/settings")):
        first.get_by_role("button", name="Save").click()
    draft.locator("input").fill("new draft")
    draft.locator("input").blur()
    held.pop().fulfill(json={"ok": True})
    expect(first.get_by_role("button", name="Save")).to_be_enabled()
    expect(first.locator("[data-extension-settings-status]")).to_have_text(
        "Earlier changes saved. Your latest edits are unsaved." if edited == "settings" else "Saved.")
    _nav(page, "chat")
    _nav(page, "settings")
    # If the return starts a hydration, let it settle before checking the draft.
    page.wait_for_load_state("networkidle")
    expect(draft.locator("input")).to_have_value("new draft")
    assert writes == [("settings", "sent")]
    draft.get_by_role("button", name="Save").click()
    expect(draft.locator("[data-extension-settings-status]")).to_have_text("Saved.")
    assert writes[-1] == (edited, "new draft")
    page.close()


def test_new_mcp_server_survives_back_until_discard(subscription_ui):
    page, _ = _page(subscription_ui, 1360, 900)
    page.goto(subscription_ui["url"] + "/#skills")
    editor = open_settings(page, "tools/+new")
    name = editor.locator('[data-mcp-field="name"]')
    name.fill("Draft server")
    header_back(page).click()
    add = settings_page(page, "tools").locator("[data-tools-add]")
    add.click()
    assert name.input_value() == "Draft server"
    editor.get_by_role("button", name="Discard", exact=True).click()
    add.click()
    assert name.input_value() == ""
    page.close()


@pytest.mark.parametrize("start_width,end_width", [(390, 1087), (1440, 390)])
@pytest.mark.parametrize("method", ["button", "escape", "browser-back"])
@pytest.mark.parametrize("family", ["mcp", "skill"])
@pytest.mark.parametrize("draft", [False, True], ids=["clean", "draft"])
def test_retained_form_survives_accounts_then_another_extension(subscription_ui, start_width, end_width, method, family, draft):
    """S → Accounts → T → Accounts → S uses the real shared stack, not a callback that reopens a route.
    Both a clean form and explicit-Save words survive the second visit to the same section."""
    from playwright.sync_api import expect

    ui = subscription_ui
    page, _reveals = _page(ui, start_width, 844)
    values, saves = {"address": "stored address"}, []
    saved_servers = [dict(SERVER)]

    def mcp_settings(route):
        if route.request.method == "POST":
            saved_servers[:] = route.request.post_data_json["MCP_SERVERS"]
            route.fallback()  # the fixture records the write and acknowledges it
        else:
            route.fulfill(json={**ui["settings"], "MCP_SERVERS": saved_servers})

    def skill_values(route):
        if route.request.method == "POST":
            saves.append(route.request.post_data_json)
            values.update(saves[-1])
        route.fulfill(json=dict(values))

    page.route("**/api/extensions/gate_skill/settings", skill_values)
    if family == "mcp" and draft:
        page.route("**/api/settings", mcp_settings)
    page.goto(ui["url"] + "/#skills")
    path = "tools/docs" if family == "mcp" else "skill/gate_skill"
    selector = '[data-mcp-field="url"]' if family == "mcp" else '[name="address"]'
    original = open_settings(page, path)
    field = original.locator(selector)
    field.wait_for(state="visible")
    expected = "https://draft.example.test/mcp" if family == "mcp" else "typed address"
    if draft:
        field.fill(expected)
    else:
        expected = field.input_value()
    field.focus()
    page.evaluate("""path => { window.__retainedS = document.querySelector(`[data-settings-page="${path}"]`); }""", path)
    assert page.evaluate("() => window.__ouroSettings.open('accounts')") is not False
    settings_page(page, "accounts").wait_for(state="visible")
    first_return = page.evaluate("() => window.__ouroLayers.returnPage().id")
    assert page.evaluate("() => window.__ouroSettings.open('tools/+new')") is not False
    settings_page(page, "tools/+new").locator('[data-mcp-card]').wait_for(state="visible")
    assert page.evaluate("() => !window.__retainedS.isConnected"), "T displaces S, so custody must preserve it off DOM"
    page.set_viewport_size({"width": end_width, "height": 844})
    page.locator(HOME).wait_for(state="visible" if end_width == 1087 else "hidden")
    assert header_back(page).get_attribute("aria-label") == "Back to Settings › Accounts and keys"
    _goes(page, method)
    settings_page(page, "accounts").wait_for(state="visible")
    assert page.locator("#page-settings.active").count() == 1
    assert page.evaluate("() => window.__ouroLayers.page().id") == first_return
    assert page.url.startswith(ui["url"]), "the first return stays in the app"
    _goes(page, method)
    original.wait_for(state="visible")
    assert page.evaluate("""path => document.querySelector(`[data-settings-page="${path}"]`) === window.__retainedS""", path)
    assert field.input_value() == expected
    page.wait_for_function("""([path, selector]) => document.querySelector(`[data-settings-page="${path}"] ${selector}`) === document.activeElement""",
                           arg=[path, selector])
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null"), "both owed returns were consumed exactly once"
    assert page.url.startswith(ui["url"]), "the second return must not navigate to about:blank"
    if draft:
        if family == "mcp":
            before = len(ui["posts"])
            original.locator('[data-editor-save]').click()
            page.wait_for_function("() => document.querySelector('#page-settings [data-editor-result]')?.textContent.includes('Saved')")
            writes = [body for endpoint, body in ui["posts"][before:] if endpoint == "/api/settings" and "MCP_SERVERS" in body]
            assert len(writes) == 1 and writes[0]["MCP_SERVERS"][0]["url"] == expected
        else:
            assert saves == [], "navigation does not change the explicit Save policy"
            original.locator('button[type="submit"]').click()
            page.wait_for_function("() => document.querySelector('#page-settings [data-extension-settings-status]')?.textContent.includes('Saved')")
            assert saves == [{"address": expected}]
        header_back(page).click()
        original.wait_for(state="detached")
        endpoint = "/api/settings" if family == "mcp" else "/api/extensions/gate_skill/settings"
        with page.expect_response(lambda res: res.request.method == "GET" and res.url.endswith(endpoint)) as readback:
            reopened = open_settings(page, path)
        stored = readback.value.json()
        assert (stored["MCP_SERVERS"][0]["url"] if family == "mcp" else stored["address"]) == expected
        expect(reopened.locator(selector)).to_have_value(expected)
        assert reopened.evaluate("el => el !== window.__retainedS")
    page.close()


@pytest.mark.parametrize("draft", [False, True], ids=["clean", "draft"])
def test_map_choice_releases_clean_mcp_origin_and_keeps_existing_unsaved_draft(subscription_ui, draft):
    ui = subscription_ui
    page, _reveals = _page(ui, 390, 844)
    page.goto(ui["url"] + "/#skills")
    original = open_settings(page, "tools/docs")
    field = original.locator('[data-mcp-field="url"]')
    field.wait_for(state="visible")
    if draft:
        field.fill("https://draft.example.test/mcp")
    page.evaluate("""window.__retainedS = document.querySelector('[data-settings-page="tools/docs"]')""")
    page.evaluate("() => window.__ouroSettings.open('accounts')")
    settings_page(page, "accounts").wait_for(state="visible")
    page.evaluate("() => window.__ouroSettings.open('tools/+new')")
    settings_page(page, "tools/+new").locator('[data-mcp-card]').wait_for(state="visible")
    _nav(page, "chat")
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null")
    page.set_viewport_size({"width": 1087, "height": 844})
    reopened = open_settings(page, "tools/docs")
    reopened.locator('[data-mcp-card]').wait_for(state="visible")
    same = page.evaluate("""() => document.querySelector('[data-settings-page="tools/docs"]') === window.__retainedS""")
    assert same is draft, "the map releases a clean held origin, while the editor's unsaved policy retains a draft"
    assert reopened.locator('[data-mcp-field="url"]').input_value() == ("https://draft.example.test/mcp" if draft else SERVER["url"])
    page.close()


def _scrolled(server):
    """A server's page read down to 420 px, whatever its own height."""
    server.evaluate("""el => {
        if (!el.querySelector('[data-test-spacer]')) {
            const spacer = document.createElement('div');
            spacer.dataset.testSpacer = '1';
            spacer.style.height = '1200px';
            el.appendChild(spacer);
        }
        el.scrollTop = 420;
        el.dispatchEvent(new Event('scroll'));
    }""")
    assert server.evaluate("el => el.scrollTop") == 420


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_the_icon_shows_a_servers_page_as_it_was_left_and_back_leads_through_its_pages(subscription_ui, width, height):
    ui = subscription_ui
    page, _reveals = _page(ui, width, height)
    page.route("**/api/skill-sources", lambda route: route.fulfill(json={"sources": []}))
    page.route("**/api/skill-catalog**", lambda route: route.fulfill(json={"items": [], "sources": []}))
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")

    server = open_settings(page, "tools/docs")
    name = server.locator('[data-mcp-field="name"]')
    name.fill("Kept across the window")
    card = server.locator("[data-mcp-card]")
    card.locator("[data-mcp-more] > summary").click()
    card.locator("[data-mcp-header-toggle]").first.click()
    revealed = card.locator(".settings-secret-value").first
    revealed.wait_for(state="visible")
    _scrolled(server)

    _nav(page, "chat")
    _nav(page, "settings")
    server.wait_for(state="visible")
    assert name.input_value() == "Kept across the window"
    assert server.evaluate("el => el.scrollTop") == 420
    assert revealed.is_hidden()
    assert SECRET not in page.locator(SETTINGS).evaluate("el => el.textContent")
    setup_browser.capture(page, f"extensions-window-revisit-{width}x{height}")

    # Back goes up one page at a time, through the pages the address lies over, whoever opened it.
    assert header_back(page).get_attribute("aria-label") == "Back to Docs"
    header_back(page).click()
    settings_page(page, "extensions/server/docs").wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to Extensions"
    header_back(page).click()
    settings_page(page, "extensions").wait_for(state="visible")
    assert _row(page, "extensions/sources").is_visible()
    _row(page, "extensions/browse").click()
    page.locator("#skills-pane-browse").wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to Extensions"
    header_back(page).click()
    settings_page(page, "extensions").wait_for(state="visible")
    row = page.locator(EXTENSIONS_ROW)
    if width < 720:
        assert header_back(page).get_attribute("aria-label") == "Back to Settings"
        header_back(page).click()
        row.wait_for(state="visible")
        page.wait_for_function("() => document.activeElement?.dataset.settingsOpen === 'extensions'")
    else:
        assert header_back(page).count() == 0 and row.get_attribute("aria-current") == "page"

    # The row starts at Extensions, as every row starts at its page; the typed words are found on the server's page again.
    row.click()
    settings_page(page, "extensions").wait_for(state="visible")
    _row(page, "tools").click()
    settings_page(page, "tools").locator('[data-entry-id="docs"] [data-entry-open]').click()
    server.wait_for(state="visible")
    assert name.input_value() == "Kept across the window"
    assert page.evaluate("() => window.__ouroLayers.returnPage() === null")
    page.close()


@pytest.mark.parametrize("width,height", SIZES, ids=["desk", "phone"])
def test_a_key_lands_in_the_page_it_opens_and_an_address_starts_at_the_top(subscription_ui, width, height):
    ui = subscription_ui
    page, _reveals = _page(ui, width, height)
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")

    # Enter on the row goes into its page, where the next Tab finds the first row; Enter there goes on into the servers.
    row = page.locator(EXTENSIONS_ROW)
    row.focus()
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.activeElement?.dataset.settingsPage === 'extensions'")
    _row(page, "tools").focus()
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.activeElement?.dataset.settingsPage === 'tools'")
    page.keyboard.press("Escape")
    page.wait_for_function("() => document.activeElement?.dataset.extensionsOpen === 'tools'")

    # A page asked for by its address, as a room's button does, starts at its top though it was left further down; the
    # icon brings it back where it stood (the test above).
    server = open_settings(page, "tools/docs")
    _scrolled(server)
    _nav(page, "chat")
    assert page.evaluate("() => window.__ouroSettings.open('tools/docs')") is not False
    server.wait_for(state="visible")
    assert server.evaluate("el => el.scrollTop") == 0
    assert header_back(page).get_attribute("aria-label") == "Back to Docs"

    # Asked for from another page of Settings, it owes that page the way back.
    open_settings(page, "appearance")
    assert page.evaluate("() => window.__ouroSettings.open('tools/docs')") is not False
    settings_page(page, "tools/docs").wait_for(state="visible")
    assert header_back(page).get_attribute("aria-label") == "Back to Settings › Appearance"
    header_back(page).click()
    settings_page(page, "appearance").wait_for(state="visible")

    # The search finds Extensions by its name and opens the page itself.
    if width < 720:
        header_back(page).click()
    search_settings(page, "Extensions")
    page.locator(f'{HOME} [data-settings-result="home:skills"]').click()
    settings_page(page, "extensions").wait_for(state="visible")
    settings_page(page, "tools/docs").wait_for(state="detached")
    page.close()


@pytest.mark.parametrize("method", ["button", "escape", "browser-back"])
def test_the_order_of_back_survives_desktop_narrowing(subscription_ui, method):
    ui = subscription_ui
    page, _ = _page(ui, 1360, 900)
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")
    settings_page(page, "models").wait_for(state="visible")
    page.locator(EXTENSIONS_ROW).click()
    _row(page, "tools").click()
    settings_page(page, "tools").locator('[data-entry-id="docs"] [data-entry-open]').click()
    server = settings_page(page, "tools/docs")
    server.locator("[data-mcp-card]").wait_for(state="visible")
    _nav(page, "chat")
    _nav(page, "settings")
    server.wait_for(state="visible")
    assert page.locator(SETTINGS).evaluate("el => el.getBoundingClientRect().width") >= 640
    levels = "() => window.__ouroLayers.ids().filter(id => id.startsWith('settings-level-'))"
    beside = page.evaluate(levels)
    assert len(beside) == 2 and page.evaluate("() => window.__ouroLayers.top()") == beside[-1]

    # Narrow the section below 40rem while staying in the docked desktop shell: Extensions, beside the list until now,
    # hides it and becomes the first of the three to go back through.
    page.set_viewport_size({"width": 742, "height": 900})  # the window is 152 px narrower
    page.locator(HOME).wait_for(state="hidden")
    page.wait_for_function(levels.replace("() =>", "() => 3 === (") + ").length")
    assert page.locator("html").get_attribute("data-layout") == "docked"
    assert 585 <= page.locator(SETTINGS).evaluate("el => el.getBoundingClientRect().width") <= 595
    assert page.evaluate(levels)[1:] == beside
    for name, words in [("tools", "Back to MCP servers"), ("extensions", "Back to Extensions"), ("", "Back to Settings")]:
        assert header_back(page).get_attribute("aria-label") == words
        _goes(page, method)
        settings_page(page, name).wait_for(state="visible")
        assert top_path(page) == name
    assert page.evaluate("() => window.__ouroLayers.returnPage()") is None
    assert page.url.startswith(ui["url"])
    page.close()
