"""The home of Settings in a browser (docs/DESIGN.md "Settings"): every row says its fact or that it was not read,
Ouroboros's card lists what waits for the owner and never a fact nobody read, search finds a row by the words it had
and opens its page at that row, the Ask line leaves the words in Main as a draft, and a skill's form opened from the
Skills page leads back there."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._skills_page_harness import open_rows
from tests.settings_browser_helpers import HOME, home_answer, needs, open_settings, search_settings, settings_page, top_path
from tests.settings_section_helpers import header_back, lead_name, show_card, show_page

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

STARTS = ("/api/model-catalog", "/api/review-pool", "/api/claudexor/wake", "/api/claudexor/status", "/api/mcp/refresh")
WAITING = {"restart_required": True, "restart_keys": ["OUROBOROS_SKILLS_REPO_PATH"], "restart_source_unknown_keys": [],
           "unknown_keys": [], "local_model": {"status": "ready", "pending_keys": [], "unknown_keys": [], "summary": ""}, "summary": ""}


def _paths(ui):
    return [url.split("?")[0].split("://", 1)[1].split("/", 1)[1] for url in ui["reads"]]


# The list's own read of the roster (settings_home.js READS.roster): the engine's passive view, the one Costs reads,
# which starts and refreshes nothing. Any other read of the status is an explicit check, one with more or other
# words in its query too.
PASSIVE_ROSTER = "/api/claudexor/status?view=quota"


def _passive_roster(url):
    """That exact request: its path and its whole query."""
    parts = urlsplit(url)
    return f"{parts.path}?{parts.query}" == PASSIVE_ROSTER


def _starts(ui):
    """The reads that start or refresh something (a daemon, a catalogue, a poll): every STARTS read but the passive roster."""
    return [url for url in ui["reads"] if not _passive_roster(url)
            and any(("/" + url.split("?")[0].split("://", 1)[1].split("/", 1)[1]).startswith(start) for start in STARTS)]


@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
def test_the_home_answers_from_passive_reads_and_the_card_lists_what_waits(subscription_ui, width, height):
    ui = subscription_ui
    ui["settings"]["OUROBOROS_SAFETY_OWNER_RULES"] = "Ask before any payment."
    ui["settings"]["_meta"]["restart_state"] = dict(WAITING)
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    ui["reads"].clear()
    page.goto(ui["url"] + "/#settings")
    card = show_card(page)
    for row in ("rules", "accounts"):  # each answers once its read has come back
        page.wait_for_function("(row) => document.querySelector(`#page-settings [data-settings-open=${row}] [data-settings-answer]`)"
                               "?.textContent", arg=row)

    # One fact per row, from what was read; nothing the home shows started a daemon, a catalogue or a poll. The
    # accounts are counted from the engine's passive roster (PR #3393), the read Costs makes, which starts nothing.
    assert home_answer(page, "models") == "gpt-test"
    assert home_answer(page, "rules") == "Written"
    assert home_answer(page, "agents") == "1 of 1 on"
    assert home_answer(page, "accounts").startswith("2 accounts")
    assert home_answer(page, "storage") == "Not measured"
    assert [url for url in ui["reads"] if _passive_roster(url)], "the list asks the engine's passive roster"
    assert not _starts(ui), ui["reads"]

    # The card: who it is, its state, and what waits for the owner. A fact nobody read is said by its own row, never
    # as a line of the card (docs/DESIGN.md "Settings"; the approved shell, PR #3369, took the card's Check away).
    assert card.locator(".settings-being-name").inner_text().strip() == "Ouroboros"
    # The socket may open after the home's reads; its open repaints the card (settings_home.js), with no new read.
    page.wait_for_function("() => document.querySelector('#page-settings [data-being-state]')?.textContent.trim() === 'Online'",
                           timeout=10_000)
    assert needs(page) == ["restart:restart"]
    assert card.locator("[data-being-count]").inner_text().strip() == "One thing needs you"
    assert "nothing" not in card.inner_text().lower()
    setup_browser.capture(page, f"settings-home-card-{width}x{height}")

    assert "api/claudexor/wake" not in _paths(ui)

    # Restart asks first, in the shared confirmation; the row stays until the server says nothing waits.
    restart = card.locator('[data-needs="restart"]')
    assert restart.locator(".ui-row-title").inner_text().strip() == "Restart to apply: Skills folder"
    restart.locator("[data-need-action]").click()
    dialog = page.locator(".confirm-dialog-backdrop")
    dialog.wait_for(state="visible")
    dialog.get_by_role("button", name="Cancel").click()
    dialog.wait_for(state="detached")
    assert "restart:restart" in needs(page)
    ui["settings"]["_meta"]["restart_state"] = {**WAITING, "restart_required": False, "restart_keys": []}
    # The list reads its answers when it comes on screen (settings.js look, #3470), not at a press beside it: Settings
    # shown again after another page reads what waits again.
    show_page(page, "widgets")
    ui["reads"].clear()
    show_page(page, "settings")
    page.wait_for_function("() => !document.querySelector('#page-settings [data-needs=restart]')")
    # That read is the list's own again: the engine's passive roster, asked exactly, and nothing that starts or refreshes.
    assert [url for url in ui["reads"] if _passive_roster(url)], ("the list asks the engine's passive roster again", ui["reads"])
    assert not _starts(ui), ui["reads"]
    assert not card.locator("[data-being-count]").is_visible(), "nothing waits: the card says who it is and its state"
    page.close()


DOWN = "ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception) [ConnectError: All connection attempts failed]"
AT = "2026-12-20T12:00:00Z"


@pytest.mark.parametrize("width,height", [(1087, 740), (390, 844), (320, 640)])
def test_a_stopped_tool_server_is_named_on_the_list_and_asked_again_from_the_card(subscription_ui, width, height):
    """The first list names the server and marks the row; the card says the cause and has its one button, which asks once,
    keeps the keyboard, says why it did not help, and leaves only when the server gave its list again."""
    from playwright.sync_api import expect

    ui, phone = subscription_ui, width < 720
    slack = {"id": "slack", "name": "Slack", "enabled": True, "transport": "stdio", "tool_count": 11, "listed_at": AT, "last_error": DOWN,
             "latest_attempt": {"at": AT, "ok": False, "error": DOWN, "partial": False},
             "latest_call": {"ok": False, "code": "MCP_TIMEOUT", "at": AT, "since": AT}}
    asked = []
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=phone)
    page.route("**/api/mcp/status", lambda route: route.fulfill(json={"enabled": True, "sdk_available": True, "servers": [slack], "weights": {}}))
    page.route("**/api/mcp/refresh", lambda route: asked.append(route))
    page.goto(ui["url"] + "/#settings")
    card = show_card(page)
    row = card.locator('[data-need-id="slack"]')
    title, note, button = row.locator(".ui-row-title"), row.locator(".ui-row-meta"), row.locator("[data-need-action]")
    expect(title).to_have_text("Slack stopped")
    expect(note).to_have_text("No answer in time")
    expect(button).to_have_text("Reconnect")
    expect(button).to_be_in_viewport(ratio=1)
    door = page.locator(f'{HOME} [data-settings-open="extensions"]')
    expect(door.locator("[data-settings-answer]")).to_have_text(re.compile(r"^Slack stopped · .*1 of 1 MCP server on$"))
    expect(door.locator('.settings-door-mark[data-hue="owner"]')).to_be_attached()
    expect(card.locator("[data-being-count]")).to_have_text("One thing needs you")
    setup_browser.capture(page, f"settings-stopped-server-{width}x{height}")
    assert not asked, "showing Settings asks nothing"

    place = button.bounding_box()
    button.focus()
    with page.expect_request("**/api/mcp/refresh"):
        page.keyboard.press("Enter")
    expect(note).to_have_text("Asking again...")
    page.keyboard.press("Enter")
    assert button.evaluate("button => document.activeElement === button") and button.bounding_box() == place, "held where it stands"
    assert [route.request.post_data_json for route in asked] == [{"server_id": "slack"}], "one question"
    asked.pop().fulfill(json={"server_id": "slack", "ok": False, "published": True, "retained_previous": True, "tool_count": 11, "error": DOWN})
    expect(note).to_have_text("Its tools still could not be listed")
    stands, words = button.bounding_box(), [title.bounding_box(), note.bounding_box()]
    assert [stands[side] for side in ("x", "width", "height")] == [place[side] for side in ("x", "width", "height")], (place, stands)
    assert words[0]["y"] <= stands["y"] and stands["y"] + stands["height"] <= words[1]["y"] + words[1]["height"], "beside the words, not under Details"
    details = row.locator("summary")
    details.tap() if phone else details.click()
    expect(row.locator(".ui-result-details")).to_have_text(DOWN)
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth"), "the raw words wrap inside the card"
    setup_browser.capture(page, f"settings-stopped-server-still-{width}x{height}")

    with page.expect_request("**/api/mcp/refresh"):
        button.tap() if phone else button.click()
    slack.update(last_error="", tool_count=12, latest_attempt={"at": AT, "ok": True, "error": "", "partial": False})
    slack.pop("latest_call")
    asked.pop().fulfill(json={"server_id": "slack", "ok": True, "complete": True, "published": True, "tool_count": 12})
    expect(title).to_have_text("Slack answers again")
    expect(note).to_have_text("12 tools")
    expect(button).to_have_count(0)
    expect(card.locator("[data-being-count]")).to_be_hidden()
    expect(door.locator("[data-settings-answer]")).not_to_contain_text("stopped")
    setup_browser.capture(page, f"settings-stopped-server-again-{width}x{height}")
    show_page(page, "widgets")
    show_page(page, "settings")
    expect(row).to_have_count(0)
    page.close()


@pytest.mark.parametrize("width,first", [(1087, 3), (390, 2)])
def test_servers_that_answer_again_hide_none_of_those_that_wait(subscription_ui, width, first):
    """The card shows its first two or three rows; a row that only says a server answers again takes no place among them."""
    from playwright.sync_api import expect

    ui, names = subscription_ui, ["Slack", "Docs", "Mail", "Notes", "Files", "Maps"]
    bad = {"at": AT, "ok": False, "error": DOWN, "partial": False}
    servers = [{"id": name.lower(), "name": name, "enabled": True, "transport": "stdio", "tool_count": 3, "listed_at": AT, "last_error": DOWN,
                "latest_attempt": bad} for name in names]
    page = ui["new_page"](viewport={"width": width, "height": 844}, has_touch=width < 720)
    page.route("**/api/mcp/status", lambda route: route.fulfill(json={"enabled": True, "sdk_available": True, "servers": servers, "weights": {}}))

    def listed(route):
        server = next(one for one in servers if one["id"] == route.request.post_data_json["server_id"])
        server.update(last_error="", latest_attempt={**bad, "ok": True, "error": ""})
        route.fulfill(json={"server_id": server["id"], "ok": True, "complete": True, "published": True, "tool_count": 3})

    page.route("**/api/mcp/refresh", listed)
    page.goto(ui["url"] + "/#settings")
    card = show_card(page)
    waits, more = card.locator("[data-waits]:visible"), card.locator("[data-needs-more]")
    expect(waits).to_have_count(first)
    for back in names[:2]:
        card.get_by_role("button", name=f"Reconnect: {back}", exact=True).click()
        expect(card.locator(f'[data-need-id="{back.lower()}"]')).to_contain_text(f"{back} answers again")
        expect(waits).to_have_count(first)
    expect(more).to_be_visible()
    setup_browser.capture(page, f"settings-servers-back-{width}")
    page.close()


@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
def test_search_opens_a_row_where_it_lives_and_the_ask_line_leaves_a_draft(subscription_ui, width, height):
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    page.goto(ui["url"] + "/#settings")
    page.locator(HOME).wait_for(state="visible")
    # The search is a one-line field inside its capsule: words longer than the field end in an ellipsis, as in every
    # one-line field (the shared rule names the capsule's `[type="search"]` entry itself).
    assert page.locator("#settings-search").evaluate("n => getComputedStyle(n).textOverflow") == "ellipsis"

    # A tab Settings had still leads somewhere; an old label finds the row that replaced it.
    assert "home:permissions" in search_settings(page, "behavior")
    home = page.locator(HOME)
    assert "MCP_ENABLED" in search_settings(page, "Use MCP servers")
    mcp = home.get_by_role("button", name="Use MCP servers Extensions › MCP servers", exact=True)
    assert mcp.get_attribute("data-settings-result") == "MCP_ENABLED"
    assert search_settings(page, "REGISTRY URL") == ["OUROBOROS_CLAWHUB_REGISTRY_URL"]
    setup_browser.capture(page, f"settings-search-{width}x{height}")
    home.get_by_role("button", name="ClawHub address Extensions › Sources › Skill sources", exact=True).click()
    level = settings_page(page, "skill-sources")
    level.wait_for(state="visible")
    page.wait_for_function("() => document.activeElement?.id === 'setting-OUROBOROS_CLAWHUB_REGISTRY_URL'")
    assert lead_name(page) == "Skill sources"

    # Words no setting has: the list says so, and the last line hands them to Ouroboros.
    open_settings(page, "")
    assert search_settings(page, "never email my clients") == []
    assert "No setting has these words." in page.locator(HOME).inner_text()
    posts = len(ui["posts"])
    page.locator(f"{HOME} [data-settings-ask]").click()
    page.locator("#page-chat").wait_for(state="visible")
    assert page.locator("#page-chat #chat-input").input_value() == "never email my clients"
    assert len(ui["posts"]) == posts, "a draft: nothing was sent and nothing was saved"
    # A draft that is already there stays.
    open_settings(page, "")
    search_settings(page, "quiet")
    page.locator(f"{HOME} [data-settings-ask]").click()
    page.locator("#page-chat").wait_for(state="visible")
    assert page.locator("#page-chat #chat-input").input_value() == "never email my clients"
    page.close()


SKILLS = {"skills": [dict(name=f"gate_skill_{i}", description="An installed skill.", enabled=True, loaded=True, live_loaded=True,
                          type="extension", review_status="pass", review_gate="pass", source="self_authored") for i in range(8)],
          "live": {"settings_sections": [dict(skill="gate_skill_7", section_id="config", key="gate_skill_7:config", title="Gate skill settings",
              render={"components": [{"type": "form", "id": "form", "route": "settings", "submit_label": "Save",
                                      "fields": [{"name": "address", "label": "Address", "type": "text"}]}]})]}}


def test_a_skill_form_opened_from_skills_leads_back_to_skills(subscription_ui):
    """A skill's own form is a level over the Skills page it was opened from, with Back to Skills."""
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": 320, "height": 640}, has_touch=True)
    page.route("**/api/extensions", lambda route: route.fulfill(json=SKILLS))
    page.goto(ui["url"] + "/#skills")
    # The old address opens Extensions in Settings; its Skills row opens the installed skills.
    settings_page(page, "extensions").locator('[data-extensions-open="extensions/skills"]').click()
    skills = settings_page(page, "extensions/skills")
    card = page.locator('.skills-installed-card[data-skill="gate_skill_7"]')
    card.wait_for(state="visible")
    offered = skills.locator('[role="menuitem"][data-skill-action="open_settings"]').evaluate_all(
        "items => items.map((item) => item.dataset.skill)")
    assert offered == ["gate_skill_7"], "only the skill that registered a form offers its settings"
    open_rows(page, "gate_skill_7")

    def open_form():
        card.locator("[data-skill-menu-trigger]").click()
        # The open menu lies over the page, outside its card.
        page.locator('[role="menuitem"][data-skill-action="open_settings"][data-skill="gate_skill_7"]:visible').click()

    card.locator("[data-skill-menu-trigger]").scroll_into_view_if_needed()
    kept = skills.locator(".skills-scroll").evaluate("node => node.scrollTop")
    assert kept > 0, "the Skills list scrolls at this size, so its place is worth keeping"
    open_form()
    level = settings_page(page, "skill/gate_skill_7")
    level.wait_for(state="visible")
    level.locator("[data-extension-settings-form]").wait_for(state="visible")
    # On a phone the page's one leading control is its Back, in the header before the page's name: the places
    # control gives way to it (docs/DESIGN.md "Page header").
    back = header_back(page)
    assert back.is_visible() and back.get_attribute("aria-label") == back.get_attribute("title") == "Back to Skills"
    assert lead_name(page) == "Gate skill settings"
    assert page.locator("#page-settings .app-page-header [data-mobile-nav-toggle]").is_hidden()
    assert skills.is_hidden(), "the form lies over Skills, which stays drawn under it"
    assert page.locator("#extension-settings-sections").count() == 1
    # Only the opened skill's route was read for values.
    assert [path for path in _paths(ui) if path.startswith("api/extensions/")] == ["api/extensions/gate_skill_7/settings"]
    setup_browser.capture(page, "settings-skill-form-320x640")
    page.keyboard.press("Escape")
    skills.wait_for(state="visible")
    level.wait_for(state="detached")
    assert top_path(page) == "extensions/skills", "a local child closes back to the retained Skills page, and closes nothing else"
    assert skills.locator(".skills-scroll").evaluate("node => node.scrollTop") == kept
    # The named header Back does the same.
    open_form()
    level.wait_for(state="visible")
    header_back(page).click()
    skills.wait_for(state="visible")
    page.close()
