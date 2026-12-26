"""Settings › Agents in a browser (docs/DESIGN.md "Settings"): the list of heads with a switch, and one agent's page.

One scene (consilium, astra's worry 4): an agent's page holds an unsaved description while switches on OTHER agents
write at once: the last reviewer's asks first and sends the same body again with the flag, a re-check row's goes
through the checker's endpoint like every roster write, and after leaving Settings and returning the switches hold
and the unsaved description was published by none of them. Then the look: the list and the page at the owner's
window and at 320 x 640, both themes, with no sideways scroll. Reviewers is its own scene: who reviews is read there
without a switch, and chosen for a moment by whole-row checks under a bar that hides neither the first agent, nor what
the keyboard reaches, nor itself among the words passing under it; neither a press nor an ordinary answer moves a row.

The roster's server half is a fake here, answering as PINS section 6 pins it (`_meta.tokens`, `if_unchanged`, a
receipt in `changes`, the `empty_review_pool` refusal): marked LANE A below, to be run against the real endpoint on
the integrated tree."""
from __future__ import annotations

import copy
import json

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import (
    LANGUAGES, SETTLED, go_back, install_language, open_entry, open_settings, press_editor_save, settings_page, top_path,
    wait_language)
from tests.settings_section_helpers import lead_name

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

KEY = "OUROBOROS_SUBAGENTS"
EMPTY_POOL = "no reviewers marked; mark at least one row or save with `allow_empty_review_pool`"  # the server's own
ASKS = "No agent marked Reviewer would be on, so the main model reviews alone: one model, no second opinion."


def _session(agent_id, target, use, **extra):
    return {"subagent_id": agent_id, "recommended_use": use, "route": {"kind": "agent_session", "target_id": target}, **extra}


def _api(agent_id, target, use, **extra):
    return {"subagent_id": agent_id, "recommended_use": use, "route": {"kind": "api_model", "target_id": target}, **extra}


SCENE = [
    _session("reviewer", "codex=gpt-test", "Meticulous reviewer. Give it the whole repository.", review_eligible=True),
    _api("recheck", "deepseek/deepseek-v5", "Reads only the packet it is given.", delivery="packet", rechecks_flags=True),
    _api("scout", "openai::gpt-6-luna", "Quick edits and scouting through code."),
]

# A realistically long list: sessions and API models, some reviewers, two switched off, one long description.
LOOK = [
    _session("a01", "claude=claude-test", "Main executor: code, front end and documents. Strong plans and long refactors across "
             "many files; double-check its numbers and anything it says about dates. Give it the whole task with the "
             "acceptance test, not a piece of it.", review_eligible=True),
    _session("a02", "codex=gpt-test", "Meticulous reviewer and code researcher. Slow, rarely wrong.", review_eligible=True, effort="xhigh"),
    _session("a03", "cursor=grok-4.7-xhigh", "Another point of view, bold hypotheses, a good critic of plans.", review_eligible=True),
    _api("a04", "moonshotai/kimi-k3.1-pro", "Cheap brainstorming in numbers; a fresh lens on product questions."),
    _api("a05", "deepseek/deepseek-v5", "Reviewer for maths and algorithms. Reads only the packet it is given.",
         review_eligible=True, delivery="packet"),
    _api("a06", "openai::gpt-6-sol", "Reviewer by API key: counted when subscriptions are exhausted.", review_eligible=True),
    _api("a07", "anthropic::claude-opus-5-5", "Opus by API key. Used when every subscription account waits for its reset."),
    _api("a08", "xiaomi/mimo-3", "Tried for translation; kept off until the next comparison.", enabled=False),
    _session("a09", "codex=gpt-6-terra", "Balanced Codex agent for everyday tasks in projects."),
    _api("a10", "meta/llama-5-405b", "Open weights, for comparisons only.", enabled=False),
]

# Reviewers longer than a screen, one of them switched off, and as many agents again that do not review.
POOL = [{**row, "review_eligible": True} if row["subagent_id"] == "a10" else row for row in LOOK] + [
    _api(f"b{number:02}", f"vendor/model-{number:02}", f"Neutral agent {number} of a list longer than a screen.",
         **({"review_eligible": True} if number <= 8 else {})) for number in range(1, 21)]


class RosterServer:
    """LANE A: the settings server's roster half as PINS section 6 pins it, kept in memory."""

    def __init__(self, ui, items, *, saved=True):
        self.ui = ui
        self.roster = {"enabled": True, "items": copy.deepcopy(items)}
        self.saved = saved
        self.version = 0
        self.posts = []

    @property
    def token(self):
        return f"roster@{self.version}"

    def agent(self, agent_id):
        return next(item for item in self.roster["items"] if item["subagent_id"] == agent_id)

    def document(self):
        meta = {**self.ui["settings"]["_meta"], "tokens": {KEY: self.token}, "effects": {KEY: "next_task"},
                "available_subagents": {"source": "configured" if self.saved else "undecided", "diagnostics": [],
                                        "candidate": None if self.saved else self.roster, "automatic": False}}
        return {**self.ui["settings"], KEY: json.dumps(self.roster) if self.saved else "",
                "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS": "", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT": 6,
                "OUROBOROS_MAX_SUBAGENT_DEPTH": 3, "OUROBOROS_SUBAGENT_WORKTREE_ROOT": "",
                "OUROBOROS_SUBAGENT_PROJECTS_ROOT": "", "_meta": meta}

    def write(self, body):
        self.posts.append(copy.deepcopy(body))
        roster = (body.get("settings") or {}).get(KEY)
        if (body.get("if_unchanged") or {}).get(KEY) != self.token:
            return 409, {"saved": False, "code": "settings_changed_elsewhere", "error": "The agents list changed elsewhere."}
        pool = [item for item in roster["items"] if item.get("review_eligible") is True and item.get("enabled") is not False]
        if roster["items"] and not pool and roster != self.roster and body.get("allow_empty_review_pool") is not True:
            return 400, {"saved": False, "code": "empty_review_pool", "error": EMPTY_POOL}
        self.roster = {"enabled": roster["enabled"], "items": [
            {key: value for key, value in item.items()
             if not (key in {"review_eligible", "rechecks_flags"} and value is False) and not (key == "enabled" and value is True)}
            for item in roster["items"]]}
        self.saved = True
        self.version += 1
        return 200, {"ok": True, "changes": {KEY: {"withheld": "structure", "token": self.token}}}

    def serve(self, page):
        def settings(route):
            if route.request.method == "GET" and "preview" not in route.request.url:
                route.fulfill(content_type="application/json", body=json.dumps(self.document()))
            else:
                route.fallback()

        def checker(route):
            status, body = self.write(route.request.post_data_json or {})
            route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

        page.route("**/api/settings*", settings)
        page.route("**/api/owner/safety-model", checker)
        return page


def _agents(ui, items, *, viewport, saved=True, language=None):
    """Settings › Agents over `items`; with `language` the install is in that language throughout
    (settings_browser_helpers.install_language)."""
    page = ui["new_page"](viewport=viewport, has_touch=viewport["width"] < 720)
    server = RosterServer(ui, items, saved=saved)
    server.serve(page)
    if language:
        install_language(page, language)
    page.goto(ui["url"] + "/#settings")
    if language:
        wait_language(page, language)
    level = open_settings(page, "agents")
    level.locator("[data-entry-id]").first.wait_for(state="visible")
    return page, server, level


def _switch(level, agent_id):
    return level.locator(f'[data-entry-id="{agent_id}"] [data-entry-switch]')


def _leave_and_return(page):
    """Go to Dashboard and come back to Settings by the app's own navigation (the drawer on a phone). A phone's page
    has one leading control, its Back (docs/DESIGN.md "Page header"): Back to the section's list, whose leading
    control opens the drawer."""
    for here, target in (("settings", "dashboard"), ("dashboard", "settings")):
        if page.locator("html").get_attribute("data-layout") == "stack":
            header = page.locator(f"#page-{here} > .app-page-header")
            toggle = header.locator("[data-mobile-nav-toggle]")
            if not toggle.is_visible():
                header.locator(".shell-back:visible").first.click()
                toggle.wait_for(state="visible")
            toggle.click()
        page.locator(f'#primary-sidebar [data-nav-page="{target}"]').click()
        page.locator(f"#page-{target}").wait_for(state="visible")
        page.locator(f"#page-{here}").wait_for(state="hidden")


def _no_sideways_scroll(page, path):
    level = settings_page(page, path)
    widths = level.evaluate("el => [el.scrollWidth, el.clientWidth, document.documentElement.scrollWidth, innerWidth]")
    assert widths[0] <= widths[1] + 1 and widths[2] <= widths[3] + 1, f"{path!r} scrolls sideways: {widths}"
    spill = level.evaluate("""el => { const edge = el.getBoundingClientRect().right + 1;
        return [...el.querySelectorAll('*')].filter((node) => node.getClientRects().length
            && node.getBoundingClientRect().right > edge && getComputedStyle(node).position !== 'fixed')
            .map((node) => node.className || node.tagName).slice(0, 5); }""")
    assert not spill, f"{path!r}: content past the page's edge: {spill}"


@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
def test_a_switch_writes_its_own_entry_and_never_an_open_form(subscription_ui, width, height):
    ui = subscription_ui
    page, server, level = _agents(ui, SCENE, viewport={"width": width, "height": height})
    assert [row.get_attribute("data-entry-id") for row in level.locator("[data-entry-id]").all()] == ["reviewer", "recheck", "scout"]
    _no_sideways_scroll(page, "agents")

    # An agent's page: an unsaved description, then Back. Nothing is written.
    editor = open_entry(page, "scout")
    assert top_path(page) == "agents/scout"
    _no_sideways_scroll(page, "agents/scout")
    editor.locator('[data-subagent-field="recommended_use"]').fill("UNSAVED WORDS")
    assert go_back(page) == "agents"
    assert server.posts == []

    # The last reviewer off: the server refuses, the shared confirm asks, and the SAME body goes again with the flag.
    level = settings_page(page, "agents")
    level.locator('[data-entry-id="reviewer"] .ui-switch').click()
    dialog = page.locator(".confirm-dialog")
    dialog.wait_for(state="visible")
    assert ASKS in dialog.inner_text() and "allow_empty_review_pool" not in dialog.inner_text()
    assert len(server.posts) == 1 and "allow_empty_review_pool" not in server.posts[0]
    dialog.locator("[data-confirm-ok]").click()
    page.wait_for_function("() => !document.querySelector('.confirm-dialog')")
    _switch(level, "reviewer").wait_for(state="attached")
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-entry-id="reviewer"] [data-entry-switch]');
        return input && !input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    first, second = server.posts
    assert second == {**first, "allow_empty_review_pool": True}, "the confirmed write is the refused body, never a newer list"
    assert server.agent("reviewer").get("enabled") is False

    # A re-check row off: the same owner transaction (the generic save would refuse it outside Cyber Pro). No
    # reviewer is on now, and the server judges every changed roster that leaves none: it asks again, for THIS roster.
    level.locator('[data-entry-id="recheck"] .ui-switch').click()
    dialog.wait_for(state="visible")
    dialog.locator("[data-confirm-ok]").click()
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-entry-id="recheck"] [data-entry-switch]');
        return input && !input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    assert len(server.posts) == 4 and server.posts[3] == {**server.posts[2], "allow_empty_review_pool": True}
    assert server.posts[2]["settings"] != first["settings"], "the second question is about its own roster"
    assert server.agent("recheck").get("enabled") is False
    assert server.agent("recheck").get("rechecks_flags") is True, "the mark stays with its row"
    assert not any(path == "/api/settings" for path, _body in ui["posts"]), "no roster write takes the generic save"
    assert level.locator("[data-entry-result]").inner_text().strip() == "Saved · applies to new tasks"

    # Leave Settings and return: the switches hold, and no write carried the unsaved description.
    _leave_and_return(page)
    level = open_settings(page, "agents")
    page.wait_for_function("""() => ['reviewer', 'recheck'].every((id) => {
        const input = document.querySelector(`#page-settings [data-entry-id="${id}"] [data-entry-switch]`);
        return input && !input.checked; })""")
    assert _switch(level, "scout").is_checked()
    assert "UNSAVED WORDS" not in json.dumps(server.posts) and "UNSAVED WORDS" not in json.dumps(server.roster)
    assert server.agent("scout")["recommended_use"] == "Quick edits and scouting through code."

    # A reviewer on again: with one in the pool the server asks nothing.
    level.locator('[data-entry-id="reviewer"] .ui-switch').click()
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-entry-id="reviewer"] [data-entry-switch]');
        return input && input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    assert len(server.posts) == 5 and "enabled" not in server.agent("reviewer")

    # The page that was left kept its unsaved form; its own Save is what publishes it, into its own entry only.
    editor = open_entry(page, "scout")
    field = editor.locator('[data-subagent-field="recommended_use"]')
    assert field.input_value() == "UNSAVED WORDS"
    assert press_editor_save(page) == "Saved · applies to new tasks"
    assert server.agent("scout")["recommended_use"] == "UNSAVED WORDS"
    assert "enabled" not in server.agent("reviewer") and server.agent("recheck").get("enabled") is False
    assert not ui["errors"].unexpected(), ui["errors"].report()


def test_a_row_the_page_is_opened_for_takes_the_focus_with_its_value(subscription_ui):
    """Search and other pages open Agents on a row: a row of the fold is revealed (the fold opens) holding its
    stored value, though the page reads after it is opened and a focused field is never rewritten; the roster's own
    row takes the focus on its switch."""
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": 1087, "height": 740})
    RosterServer(ui, SCENE).serve(page)
    page.goto(ui["url"] + "/#settings")
    depth = "OUROBOROS_MAX_SUBAGENT_DEPTH"
    level = open_settings(page, "agents", depth)
    page.wait_for_function("""row => { const at = document.activeElement;
        return at?.closest('[data-setting-row]')?.dataset.settingRow === row && at.value === '3'; }""", arg=depth)
    assert level.locator("details[data-settings-fold]").evaluate("el => el.open")
    open_settings(page, "")
    level = open_settings(page, "agents", KEY)
    page.wait_for_function("""row => { const at = document.activeElement;
        return at?.closest('[data-setting-row]')?.dataset.settingRow === row && at.getAttribute('role') === 'switch'
            && at.checked; }""", arg=KEY)
    assert not level.locator("details[data-settings-fold]").evaluate("el => el.open")
    assert not ui["errors"].unexpected(), ui["errors"].report()


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
def test_the_list_and_an_agents_page_keep_their_shape(subscription_ui, width, height, theme):
    ui = subscription_ui
    ui["fixture"]["status"]["harnesses"][2]["models"] = [{"id": "grok-4.7-xhigh"}]
    page, _server, level = _agents(ui, LOOK, viewport={"width": width, "height": height})
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    name = f"agents-{{}}-{width}x{height}-{theme}"

    # The list: the roster's switch, a head per agent (mark, name, what it is for, switch), the filter, the fold.
    assert level.locator(f'[data-setting-row="{KEY}"] [data-setting-control]').is_checked()
    assert level.locator("[data-entry-id]").count() == len(LOOK)
    assert level.locator(".agents-card-title").nth(0).inner_text().strip() == f"{len(LOOK)} agents"
    # A chip's words and count as read (flex items: innerText breaks the line between them).
    assert [" ".join(chip.inner_text().split()) for chip in level.locator("[data-agents-filter]").all()][:3] == [
        f"All {len(LOOK)}", "Reviewers 5", "Off 2"]
    head = level.locator('[data-entry-id="a02"]')
    assert head.locator(".ui-row-title").inner_text().split() == ["gpt-test/xhigh", "Reviewer"]
    assert head.locator("[data-subagent-identity]").inner_text().strip() == "Codex · agent"
    assert head.locator(".agents-head-use").inner_text().strip().startswith("Meticulous reviewer")
    assert not _switch(level, "a08").is_checked() and _switch(level, "a01").is_checked()
    box, toggle = head.bounding_box(), head.locator(".ui-switch").bounding_box()
    assert toggle["x"] + toggle["width"] <= box["x"] + box["width"] and toggle["x"] > box["x"] + box["width"] / 2, (
        "the switch keeps the row's end at every width")
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("list"))

    level.locator('[data-agents-filter="off"]').click()
    assert [row.get_attribute("data-entry-id") for row in level.locator("[data-entry-id]").all()] == ["a08", "a10"]
    level.locator('[data-agents-filter="all"]').click()
    fold = level.locator("details[data-settings-fold]")
    assert not fold.evaluate("el => el.open")
    fold.locator(":scope > summary").click()
    assert [row.get_attribute("data-setting-row") for row in fold.locator("[data-setting-row]").all()] == [
        "OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT", "OUROBOROS_MAX_SUBAGENT_DEPTH",
        "OUROBOROS_SUBAGENT_WORKTREE_ROOT", "OUROBOROS_SUBAGENT_PROJECTS_ROOT"]
    assert fold.locator('[data-setting-row="OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS"] [aria-pressed="true"]').inner_text().strip() == "Auto"
    fold.scroll_into_view_if_needed()
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("list-fold"))

    # An agent's page: its name is the title (in the section's header), then In use, what it is good at, how it runs with Save, and its removal.
    editor = open_entry(page, "a05")
    editor.wait_for(state="visible")
    assert lead_name(page) == "deepseek-v5"
    # The shell shows the level before the editor's body has drawn; read the cards once its Save stands.
    editor.locator("[data-editor-save]").wait_for(state="visible")
    assert [title.inner_text().strip() for title in editor.locator(".agents-card-title").all()] == [
        "In use", "What it is good at", "Runs on"]
    assert editor.locator('[data-subagent-field="rechecks_flags"]').count() == 0, "second check now lives on Permissions and checks › Second check"
    assert editor.locator("[data-editor-save]").is_visible() and editor.locator("[data-editor-remove]").count() == 1
    _no_sideways_scroll(page, "agents/a05")
    setup_browser.capture(page, name.format("agent"))
    editor.locator("[data-editor-remove]").scroll_into_view_if_needed()
    _no_sideways_scroll(page, "agents/a05")
    setup_browser.capture(page, name.format("agent-end"))
    assert not ui["errors"].unexpected(), ui["errors"].report()


# While who reviews is chosen, in the window's pixels: the bar and the line it must clear (the end of the level's fade, or
# the band that floats over the level), and what stands first under it, a line over the rows or an agent.
CHOICE = """level => {
    const at = (node) => node.getBoundingClientRect(), bar = at(level.querySelector('.agents-choice'));
    const band = document.querySelector('#page-settings > .app-page-header');
    const fade = at(level).top + parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--edge-length'));
    const first = [...level.querySelectorAll('.agents-choice ~ :not(.settings-rows), .settings-head')].find((node) => node.getClientRects().length);
    return { line: Math.max(fade, getComputedStyle(band).position === 'absolute' ? at(band).bottom : 0),
        top: bar.top, bottom: bar.bottom, first: at(first).top, scroll: level.scrollTop };
}"""
# Whether a press at the middle of a control reaches it: false under anything, and outside the window.
TAKES = """node => { const box = node.getBoundingClientRect();
    return node.contains(document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2)); }"""
# A stop of the keyboard put under the bar, and, once it was reached, how far below the bar it stands, an agent whole.
UNDER = """(level, stop) => { const top = (part) => level.querySelector(part).getBoundingClientRect().top;
    level.scrollTop += top(stop) - top('.agents-choice') - 4; }"""
CLEAR = """(level, stop) => { const node = level.querySelector(stop);
    return [document.activeElement === node, (node.closest('.settings-head') || node).getBoundingClientRect().top
        - level.querySelector('.agents-choice').getBoundingClientRect().bottom]; }"""


@pytest.mark.parametrize("engine,width,height,theme", [("chromium", 1100, 750, "light"), ("webkit", 1100, 750, "dark"),
                                                       ("webkit", 390, 844, "dark")])
def test_who_reviews_is_chosen_in_the_list_and_saved_as_one_write(request, monkeypatch, engine, width, height, theme):
    from playwright.sync_api import expect

    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    ui["fixture"]["status"]["harnesses"][2]["models"] = [{"id": "grok-4.7-xhigh"}]
    if engine == "chromium":  # a line of its own between the bar and the rows: Reviewer origin, while its receipt stands
        ui["backend"]["review_pool"] = {"pool": [], "excluded": [], "last_executions": {}, "row_costs": {}, "config_error": "",
                                        "migration": {"outcome": "factory", "source": "document", "snapshot": "state/1.json"}}
    page, server, level = _agents(ui, POOL, viewport={"width": width, "height": height})
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    name = f"agents-reviewers-{{}}-{width}x{height}-{theme}"
    reviewers = [row["subagent_id"] for row in POOL if row.get("review_eligible")]
    others = [row["subagent_id"] for row in POOL if not row.get("review_eligible")]
    said = level.locator("[data-reviewers-said]")

    def control(action):
        return level.locator(f'[data-subagent-field="reviewers-{action}"]')

    def head(agent_id):
        return level.locator(f'[data-entry-id="{agent_id}"]')

    def ids():
        return level.locator("[data-entry-id]").evaluate_all("rows => rows.map((row) => row.dataset.entryId)")

    def press(target):
        target.tap() if width < 720 else target.click()

    def measured(expression, *args):
        page.evaluate(SETTLED)
        return level.evaluate(expression, *args)

    # At rest: the marked agents and how many of them are on, the one that is off named, no switch, a door at each row's end.
    press(level.locator('[data-agents-filter="reviewers"]'))
    assert ids() == reviewers and level.locator(".settings-head input").count() == 0
    assert head("a10").locator(".agent-chip").all_inner_texts() == ["Off"]
    assert level.locator(".agent-chip", has_text="Reviewer").count() == 0
    assert said.inner_text().strip() == "13 of 14 enabled for review · 1 is Off, so reviews skip it"
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("rest"))
    press(head("a01").locator(".ui-row-actions > .ui-door-sign"))
    settings_page(page, "agents/a01").wait_for(state="visible")
    assert go_back(page) == "agents"
    press(level.locator('[data-agents-filter="reviewers"]'))

    # Edit, pressed where its line stands at the top: the bar is pinned there, over what comes next or close above it. The
    # first thing there comes to its 8 px margin under it; one that stands clear of it already stays, and the list with it.
    level.locator("[data-reviewers]").evaluate("node => node.scrollIntoView({ block: 'start' })")
    before = measured("el => el.scrollTop")
    press(control("edit"))
    at = measured(CHOICE)
    stood = at["first"] + at["scroll"] - before  # where it would stand, had the list not moved
    assert at["first"] == pytest.approx(max(stood, at["bottom"] + 8), abs=1) and at["first"] <= at["bottom"] + 24, (before, at)
    assert ids() == reviewers + others and said.inner_text().strip() == "14 chosen"
    assert level.locator(".agents-choice-rest").inner_text().strip() == "Other agents"
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("choice"))

    # A press on a row's words, on its check or on its mark, and Space on the check, are one press of that check each:
    # none opens the agent, and none moves the row.
    check, place = head("a02").locator("input"), head("a02").bounding_box()
    for count, part in enumerate((".agents-head-use", "input", ".settings-head-glyph", "")):
        press(head("a02").locator(part)) if part else check.press("Space")
        assert check.is_checked() is bool(count % 2), part
        assert said.inner_text().strip() == ("14 chosen" if count % 2 else "13 chosen") and top_path(page) == "agents", part
    assert head("a02").bounding_box() == place
    press(head("a02").locator(".ui-row-title"))

    # At the end of the list the bar stands on the line it must clear, and Save and Cancel take their presses.
    level.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    press(head(others[-1]).locator(".ui-row-title"))
    at = measured(CHOICE)
    assert abs(at["top"] - at["line"]) <= 1 and control("cancel").evaluate(TAKES) and control("save").evaluate(TAKES), at
    assert ids() == reviewers + others and said.inner_text().strip() == "14 chosen" and not check.is_checked()
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("choice-end"))
    # A standing notice leaves the pinned bar both presses: it stands below the bar, and the page as it was once it leaves.
    page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
        window.__kept = showToast('The November conversation is ready to read.', 'info', { ttl: 0, haptic: false,
            action: { label: 'Open', run() {} } }); }""")
    page.evaluate(SETTLED)
    setup_browser.capture(page, name.format("choice-end-notice"))
    notice = page.evaluate("() => window.__kept.getBoundingClientRect().toJSON()")
    assert control("cancel").evaluate(TAKES) and control("save").evaluate(TAKES), (at, notice)
    assert notice["top"] >= at["bottom"], ("NOTICE_BELOW_THE_CHOICE", at, notice)
    page.evaluate("() => window.__kept.dispose()")
    page.evaluate(SETTLED)

    def bar():
        """The bar as it is drawn, inside its round corners."""
        box = {side: round(value) for side, value in level.locator(".agents-choice").bounding_box().items()}
        return page.screenshot(animations="disabled", clip={
            "x": box["x"] + 20, "y": box["y"] + 2, "width": box["width"] - 40, "height": box["height"] - 4})

    drawn = bar()
    measured("el => { el.scrollTop -= 45; }")
    unchanged = bar() == drawn
    assert unchanged, "the words passing under the bar show through it"
    if engine == "chromium":  # WebKit's Tab may pass over a check by the system's setting
        for start, stop in ((others[8], f'[data-entry-id="{others[7]}"] input'), (reviewers[0], "[data-review-pool-history] > summary")):
            level.evaluate(UNDER, stop)
            head(start).locator("input").evaluate("node => node.focus({ preventScroll: true })")
            page.keyboard.press("Shift+Tab")
            focused, below = measured(CLEAR, stop)
            assert focused and -1 <= below <= 24, (stop, focused, below)
    before = measured("el => el.scrollTop")
    control("save").evaluate("node => node.focus()")
    assert measured("el => el.scrollTop") == before, "the bar is in view already: focus on it moves nothing"
    assert server.posts == [], "nothing is written until Save"

    # Another window meanwhile marks a04 and rewrites a06: Save writes its two marks alone, once, into that list.
    server.agent("a04")["review_eligible"] = True
    server.agent("a06")["recommended_use"] = "Rewritten in another window."
    server.version += 1
    expected = copy.deepcopy(server.roster)
    for row in expected["items"]:
        if row["subagent_id"] == "a02":
            del row["review_eligible"]
        elif row["subagent_id"] == others[-1]:
            row["review_eligible"] = True
    stored = [row["subagent_id"] for row in expected["items"] if row.get("review_eligible")]
    press(control("save"))
    expect(level.locator("[data-reviewers] [data-reviewers-result]")).to_have_text("Saved · applies to new tasks")
    assert server.posts == [{"settings": {KEY: expected}, "if_unchanged": {KEY: "roster@1"}}]
    assert not any(path == "/api/settings" for path, _body in ui["posts"]), "no roster write takes the generic save"
    assert ids() == stored and said.inner_text().strip() == "14 of 15 enabled for review · 1 is Off, so reviews skip it"
    page.evaluate(SETTLED)
    assert control("edit").evaluate(TAKES), "the long list is gone: what it came to is in view, with the way back in"
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("saved"))

    # In the same visit the one taken out still stands on top. Edit, pressed by the keyboard with the list scrolled to its end:
    # the first thing, in Chromium Reviewer origin, would stand far under the bar, and comes out from under it. Cancel writes
    # nothing, and the keyboard goes on where it pressed.
    if engine == "chromium":
        level.locator("[data-review-pool-history]").wait_for()  # Reviewer origin is read again after the Save
    control("edit").focus()
    level.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    before = measured("el => el.scrollTop")
    page.keyboard.press("Enter")
    at = measured(CHOICE)
    assert at["scroll"] < before and at["bottom"] <= at["first"] <= at["bottom"] + 24, (before, at)
    assert page.evaluate("document.activeElement.dataset.subagentField") == "reviewers-cancel"
    assert ids()[:len(stored) + 1] == sorted([*stored, "a02"]) and not check.is_checked()
    check.press("Space")
    control("cancel").press("Enter")
    assert page.evaluate("document.activeElement.dataset.subagentField") == "reviewers-edit"
    assert ids() == stored and len(server.posts) == 1
    assert not ui["errors"].unexpected(), ui["errors"].report()


# What a press and an answer leave where it is: the place in the list, its length, its rows and the bar's buttons.
STANDS = """level => [level.scrollTop, level.scrollHeight, ...[...level.querySelectorAll('.settings-head, .agents-choice button')]
    .map((node) => node.getBoundingClientRect().top)]"""
# The bar, then each of its words that shows, from the top: left, top, right and bottom, with what its own box would cut off.
SAYS = """level => {
    const box = (node) => { const at = node.getBoundingClientRect();
        return [at.left, at.top, at.left + Math.max(at.width, node.scrollWidth), at.top + Math.max(at.height, node.scrollHeight)]; };
    const bar = level.querySelector('.agents-choice');
    const words = [...bar.querySelectorAll('.agents-choice-title, [data-reviewers-said], .ui-status, .ui-result')]
        .filter((node) => node.getClientRects().length && getComputedStyle(node).visibility === 'visible');
    return [box(bar), ...words.map(box).sort((a, b) => a[1] - b[1])];
}"""
REFUSED = "Settings could not be written: the disk is full. Nothing was changed."
LONGER = " ".join([REFUSED] * 3)  # taller than the air kept under the bar


@pytest.mark.parametrize("engine,width,height", [("webkit", 390, 844), ("webkit", 320, 640), ("chromium", 320, 640)])
def test_neither_a_press_nor_an_answer_moves_a_row_while_who_reviews_is_chosen(request, monkeypatch, engine, width, height):
    """On a phone, with the bar over the first agent, at the top of the list and at its end: the one reviewer is taken out,
    an agent that is Off is chosen alone, one that is on comes and goes, and the Save after every press is refused. The bar
    warns exactly while nobody on is chosen, and says an answer whole, under that warning or in the count's place, until
    the next press. At the top nothing can be scrolled out from under the bar: there the first agent, a name and a source
    alone, stands clear of it whatever it says, and takes presses on its name and on its check. An answer taller than the
    air under the bar moves the rows as it comes; the press that ends it, an ordinary answer after it and a list drawn anew
    under it move none."""
    from playwright.sync_api import expect

    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    # The reviewer, which says nothing of what it is for; an agent that is Off; and at the end one that is on.
    rows = [{**LOOK[0], "recommended_use": ""}, LOOK[7], *LOOK[1:7], LOOK[8]]
    page, server, level = _agents(ui, [{**row, "review_eligible": row is rows[0]} for row in rows],
                                  viewport={"width": width, "height": height})
    refusal = {"saved": False, "error": REFUSED}
    page.route("**/api/owner/safety-model", lambda route: route.fulfill(status=400, json=refusal))
    page.wait_for_load_state("networkidle")  # what the reads say of a row may still change its height
    level.locator('[data-agents-filter="reviewers"]').tap()
    level.locator('[data-subagent-field="reviewers-edit"]').tap()
    count, warning, answer = (level.locator(f".agents-choice {part}")
                              for part in ("[data-reviewers-said]", ".ui-status", "[data-reviewers-result]"))
    name, check = ".ui-row-title", "input"
    top, end = "el => { el.scrollTop = 0; }", "el => { el.scrollTop = el.scrollHeight; }"

    def head(agent_id):
        return level.locator(f'[data-entry-id="{agent_id}"]')

    def measured(expression):
        page.evaluate(SETTLED)
        return level.evaluate(expression)

    def refused(error):
        refusal["error"] = error
        level.locator('[data-subagent-field="reviewers-save"]').tap()
        expect(answer).to_have_text(f"Not saved. {error}")

    def stands_still(place, presses, error=REFUSED):
        """Each press, and the count it leaves in the bar: none where the warning stands instead."""
        stands = measured(STANDS)
        for agent_id, part, chosen in presses:
            head(agent_id).locator(part).tap()
            for answered in (False, True):
                if answered:
                    refused(error)
                at = (place, agent_id, part, chosen, answered)
                assert measured(STANDS) == pytest.approx(stands, abs=1), at
                assert [count.is_visible(), warning.is_visible(), answer.is_visible()] == [
                    bool(chosen) and not answered, not chosen, answered], at
                assert not chosen or count.text_content() == chosen, at
                bar, *said = level.evaluate(SAYS)
                assert all(upper[3] <= lower[1] + 1 for upper, lower in zip(said, said[1:])), (at, said)
                assert all(bar[0] <= left and right <= bar[2] and bottom <= bar[3] for left, _top, right, bottom in said), (at, bar, said)
                if place in ("top", "longer"):
                    assert stands[0] == 0 and bar[3] <= head("a01").bounding_box()["y"], (at, bar, "the bar lies over the first agent")
                    assert head("a01").locator(name).evaluate(TAKES) and head("a01").locator(check).evaluate(TAKES), at
            assert answer.evaluate(TAKES), (at, "the rows pass under the answer too")
            _no_sideways_scroll(page, "agents")
            setup_browser.capture(page, f"agents-reviewers-refused-{place}-{'count' if chosen else 'alone'}-{width}x{height}-{engine}")

    for place, scroll, presses in (
            # The first head stands at the bar's edge, so an answer lies over it: the presses after it are on heads below.
            ("first", "el => el.querySelector('.settings-head').scrollIntoView({ block: 'start' })",
             (("a01", name, ""), ("a08", check, ""), ("a02", check, "2 chosen"), ("a02", name, ""))),
            ("top", top, (("a01", name, "2 chosen"), ("a01", check, ""))),
            ("end", end, (("a09", name, "2 chosen"), ("a09", check, "")))):
        level.evaluate(scroll)
        stands_still(place, presses)

    # A taller answer: it comes in the count's place, then stands under the warning too.
    level.evaluate(top)
    head("a01").locator(check).tap()
    length = measured("el => el.scrollHeight")
    refused(LONGER)
    assert measured("el => el.scrollHeight") > length + 16, "it needs more than the air holds"
    stands_still("longer", (("a01", name, ""), ("a01", check, "2 chosen")), LONGER)
    # An ordinary answer right after it, at the top of the list, where nothing but that room holds the rows.
    stands = measured(STANDS)
    refused(REFUSED)
    assert measured(STANDS) == pytest.approx(stands, abs=1), "an ordinary answer keeps the room a taller one took"
    # Another window's change of an agent's words draws the list anew under it, here at the list's end.
    level.evaluate(end)
    stands, agent = measured(STANDS), server.agent("a05")
    agent["recommended_use"] = agent["recommended_use"].replace("maths", "Maths")
    server.version += 1
    refused(LONGER)
    expect(head("a05").locator(".agents-head-use")).to_contain_text("Maths")
    assert measured(STANDS) == pytest.approx(stands, abs=1), "a list drawn anew keeps the room a taller answer took"
    assert not ui["errors"].unexpected(), ui["errors"].report()


@pytest.fixture(params=["chromium", "webkit"])
def engine_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


# Each of an unsaved agent's In use rows as the page draws it: whether its box has one label and it is the row, the
# row's height against the touch minimum, its writing direction and how far the box stands from the row's inline end,
# and its name and description.
DRAFT_ROWS = """(page) => [...page.querySelectorAll('.agent-use')].map((row) => {
    const box = row.querySelector('input[data-subagent-field]'), r = row.getBoundingClientRect(), b = box.getBoundingClientRect();
    const style = getComputedStyle(row), px = (value) => parseFloat(value) || 0;
    const end = style.direction === 'rtl' ? b.left - r.left - px(style.borderLeftWidth) - px(style.paddingLeft)
        : r.right - px(style.borderRightWidth) - px(style.paddingRight) - b.right;
    return {name: box.dataset.subagentField, labels: box.labels.length, own: box.labels[0] === row, height: r.height,
        direction: style.direction,
        minimum: px(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min')), end: Math.round(end),
        label: box.getAttribute('aria-label'), described: (box.getAttribute('aria-describedby') || '').split(' ')
            .includes(row.querySelector('.ui-row-meta').id),
        cursor: [row, row.querySelector('.ui-row-title'), row.querySelector('.ui-row-meta')].map((node) => getComputedStyle(node).cursor)};
})"""


@pytest.mark.parametrize("width,height,direction", [(390, 844, "ltr"), (1087, 740, "ltr"), (390, 844, "rtl")])
def test_a_new_agents_boxes_are_pressed_by_their_rows(engine_ui, width, height, direction):
    """#4376: on an unsaved agent's page Available and Reviewer are boxes of the form with their own Save, and each row
    is its box's label: a press on the words or beside the box toggles that box and never its neighbour's, the box keeps
    the row's end where a saved agent's switch stands, under a finger the label is at least the touch minimum tall, Space
    and Save work, and a saved agent's switch still writes at once. The direction is the install's language's, which
    every dictionary read keeps, and each measure reads it."""
    ui = engine_ui
    page, server, level = _agents(ui, SCENE, viewport={"width": width, "height": height}, language=LANGUAGES[direction])
    level.locator("[data-subagent-add]").click()
    # The level and its boxes have geometry during their entrance. Read and press only after the level settles.
    new = settings_page(page, "agents/new").and_(page.locator(":not([data-settings-arrive])"))
    new.wait_for(state="visible")
    boxes = {name: new.locator(f'[data-subagent-field="{name}"]') for name in ("enabled", "review_eligible")}
    boxes["enabled"].wait_for(state="visible")
    rows = new.evaluate(DRAFT_ROWS)
    assert [row["name"] for row in rows] == ["enabled", "review_eligible"], rows
    for row, words in zip(rows, ("Available", "Reviewer")):
        assert row["labels"] == 1 and row["own"] and row["label"] == words and row["described"], row
        assert row["direction"] == direction and row["height"] >= row["minimum"] and abs(row["end"]) <= 1, row
        assert row["cursor"] == ["pointer"] * 3, row  # the whole row reads as its press, as the product's other label rows

    def press(locator, dx=0.0):
        """A finger's tap on a phone, the mouse on a desk: at the centre of `locator`, or `dx` px past its inline start."""
        assert locator.evaluate("node => getComputedStyle(node).direction") == direction, "the install's direction holds"
        box = locator.bounding_box()
        x = box["x"] + box["width"] / 2 if not dx else (box["x"] + box["width"] + dx if direction == "rtl" else box["x"] - dx)
        (page.touchscreen.tap if width < 720 else page.mouse.click)(x, box["y"] + box["height"] / 2)

    for name in boxes:
        before = {key: box.is_checked() for key, box in boxes.items()}
        press(new.locator(f'.agent-use:has([data-subagent-field="{name}"]) > .ui-row-title'))
        after = {key: box.is_checked() for key, box in boxes.items()}
        assert after == {**before, name: not before[name]}, (name, before, after)
        press(boxes[name], dx=6)  # just beside the box, inside its row
        assert {key: box.is_checked() for key, box in boxes.items()} == before, name
    boxes["enabled"].focus()
    page.keyboard.press("Space")
    assert not boxes["enabled"].is_checked() and server.posts == [], "a box of the form writes nothing by itself"
    new.locator('[data-subagent-field="model"]').fill("qwen/qwen3.8-max")
    new.locator("[data-editor-save]").click()
    page.wait_for_function("() => document.querySelectorAll('#page-settings [data-settings-page=\"agents\"] [data-entry-id]').length === 4")
    assert server.roster["items"][-1]["enabled"] is False and "review_eligible" not in server.roster["items"][-1]
    # A saved agent's Available is still the switch that writes at once.
    writes = len(server.posts)
    open_entry(page, "scout").locator('.agent-use:has([data-subagent-field="enabled"]) .ui-switch').click()
    page.wait_for_function("""() => { const input = [...document.querySelectorAll('#page-settings [data-settings-page="agents/scout"] [data-subagent-field="enabled"]')].at(-1);
        return input && !input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    assert len(server.posts) == writes + 1 and server.agent("scout").get("enabled") is False
    # A short drag across a draft row's word selects no letters, as on the switch a saved agent shows; what the press
    # does then is the engine's, as on the product's other label rows, so it is not asserted.
    open_settings(page, "agents/new")
    new.wait_for(state="visible")
    word = new.locator('.agent-use:has([data-subagent-field="enabled"]) > .ui-row-title').evaluate(
        """title => { const range = document.createRange(); range.selectNodeContents(title);
            const r = range.getBoundingClientRect(); return {x: r.x, y: r.y + r.height / 2, width: r.width}; }""")
    page.mouse.move(word["x"] + 3, word["y"])
    page.mouse.down()
    page.mouse.move(word["x"] + word["width"] - 3, word["y"], steps=5)
    page.mouse.up()
    assert page.evaluate("() => getSelection().toString()") == "", "a drag across the words selects nothing"
    assert not ui["errors"].unexpected(), ui["errors"].report()
