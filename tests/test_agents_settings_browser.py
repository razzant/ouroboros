"""Settings › Agents in a browser (docs/DESIGN.md "Settings"): the list of heads with a switch, and one agent's page.

One scene (consilium, astra's worry 4): an agent's page holds an unsaved description while switches on OTHER agents
write at once: the last reviewer's asks first and sends the same body again with the flag, a re-check row's goes
through the checker's endpoint like every roster write, and after leaving Settings and returning the switches hold
and the unsaved description was published by none of them. Then the look: the list and the page at the owner's
window and at 320 x 640, both themes, with no sideways scroll.

Reviewers is its own scene: who reviews is read there without a switch, and chosen for a moment by native checks whose
rows are their labels; far down a long list the bar still takes its presses, pinned on the edge it clears, a check the
keyboard reaches comes out from under it, and Save is one write of the changed marks. The desk in both engines, the
phone in WebKit.

The roster's server half is a fake here, answering as PINS section 6 pins it (`_meta.tokens`, `if_unchanged`, a
receipt in `changes`, the `empty_review_pool` refusal): marked LANE A below, to be run against the real endpoint on
the integrated tree."""
from __future__ import annotations

import copy
import json

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import (
    SETTLED, go_back, open_entry, open_settings, press_editor_save, settings_page, top_path)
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

# The Reviewers scene's roster, longer than a screen: six reviewers, one of them switched off.
POOL = [{**row, "review_eligible": True} if row["subagent_id"] == "a10" else row for row in LOOK] + [
    _api(f"b{number:02}", f"vendor/model-{number:02}", f"Neutral agent {number} of a list longer than a screen.")
    for number in range(1, 15)]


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


def _agents(ui, items, *, viewport, saved=True):
    page = ui["new_page"](viewport=viewport, has_touch=viewport["width"] < 720)
    server = RosterServer(ui, items, saved=saved)
    server.serve(page)
    page.goto(ui["url"] + "/#settings")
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
    assert [chip.inner_text().strip() for chip in level.locator("[data-agents-filter]").all()][:3] == [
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
    assert editor.locator('[data-subagent-field="rechecks_flags"]').count() == 1, "a packet reviewer may take the re-check"
    assert editor.locator("[data-editor-save]").is_visible() and editor.locator("[data-editor-remove]").count() == 1
    _no_sideways_scroll(page, "agents/a05")
    setup_browser.capture(page, name.format("agent"))
    editor.locator("[data-editor-remove]").scroll_into_view_if_needed()
    _no_sideways_scroll(page, "agents/a05")
    setup_browser.capture(page, name.format("agent-end"))
    assert not ui["errors"].unexpected(), ui["errors"].report()


# The choice's bar as a person meets it: whole in the window, clear of the scroller's fade, its buttons under nothing.
# It pins on the edge it must clear, measured: the floating band's bottom where a band floats over the level, else the
# fade's end; `edge` is that line, `top` the bar's, both from the level's top.
BAR = """level => {
    const bar = level.querySelector('.agents-choice'), box = bar.getBoundingClientRect(), page = level.getBoundingClientRect();
    const fade = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--edge-length'));
    const band = document.querySelector('#page-settings > .app-page-header');
    const floats = band && getComputedStyle(band).position === 'absolute';
    const takes = (button) => { const at = button.getBoundingClientRect();
        return button.contains(document.elementFromPoint(at.left + at.width / 2, at.top + at.height / 2)); };
    return { scrolled: level.scrollTop > 0, clear: box.top - page.top >= fade - 1, inside: box.bottom <= Math.min(page.bottom, innerHeight),
        top: box.top - page.top, edge: Math.max(fade, floats ? band.getBoundingClientRect().bottom - page.top : 0),
        height: box.height, pressed: [...bar.querySelectorAll('button')].map(takes) }; }"""

# Where a check that focus reaches stands against the bar: its top, the bar's bottom and its head's top, from the
# window's top.
UNDER = """(level, id) => {
    const head = level.querySelector(`[data-entry-id="${id}"]`), check = head.querySelector('input').getBoundingClientRect();
    return [check.top, level.querySelector('.agents-choice').getBoundingClientRect().bottom, head.getBoundingClientRect().top]; }"""


class Reviewers:
    """The Reviewers view on `level`: its own controls, its agents and what it says."""

    def __init__(self, level):
        self.level = level

    def control(self, name):
        return self.level.locator(f'[data-subagent-field="reviewers-{name}"]')

    def check(self, agent_id):
        return self.level.locator(f'[data-entry-id="{agent_id}"] [data-subagent-field="reviews"]')

    def ids(self):
        return self.level.locator("[data-entry-id]").evaluate_all("rows => rows.map((row) => row.dataset.entryId)")

    def said(self):
        return self.level.locator("[data-reviewers-said]").inner_text().strip()

    def saved(self):
        """Wait until the choice is closed over the saved reviewers, in whose line the result stands."""
        self.level.page.wait_for_function("""() => document.querySelector('#page-settings [data-reviewers] [data-entry-result]')
            ?.textContent.trim() === 'Saved · applies to new tasks'""")


@pytest.mark.parametrize("engine,width,height,theme", [("chromium", 1100, 750, "light"), ("webkit", 1100, 750, "dark"),
                                                       ("webkit", 390, 844, "dark")])
def test_who_reviews_is_chosen_in_the_list_and_saved_as_one_write(request, monkeypatch, engine, width, height, theme):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    ui["fixture"]["status"]["harnesses"][2]["models"] = [{"id": "grok-4.7-xhigh"}]
    page, server, level = _agents(ui, POOL, viewport={"width": width, "height": height})
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    name = f"agents-reviewers-{{}}-{width}x{height}-{theme}"
    view = Reviewers(level)

    def press(target):
        target.tap() if width < 720 else target.click()

    # At rest: the marked agents with who takes part, the one that is off named, no switch, one way to change it.
    press(level.locator('[data-agents-filter="reviewers"]'))
    reviewers = ["a01", "a02", "a03", "a05", "a06", "a10"]
    others = [row["subagent_id"] for row in POOL if row["subagent_id"] not in reviewers]
    assert view.ids() == reviewers and level.locator("[data-entry-switch]").count() == 0
    assert view.said() == "5 of 6 enabled for review · 1 is Off, so reviews skip it"
    assert level.locator('[data-entry-id="a10"] .agent-chip').all_inner_texts() == ["Off"]
    assert level.locator(".agent-chip", has_text="Reviewer").count() == 0
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("rest"))

    # Chosen: every agent once, the reviewers on top; the bar stands where the filters were.
    press(view.control("edit"))
    assert view.ids() == reviewers + others and view.said() == "6 chosen"
    assert level.locator(".agents-choice-rest").inner_text().strip() == "Other agents"
    assert level.locator("[data-agents-filter]").count() == 0
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("choice"))

    # A press on a row's words, on its check, on its mark, and the Space key are one press of that check each.
    ticked = True
    for target in ('.agents-head-use', '[data-subagent-field="reviews"]', '.settings-head-glyph', "Space"):
        if target == "Space":
            view.check("a02").focus()
            page.keyboard.press("Space")
        else:
            press(level.locator(f'[data-entry-id="a02"] {target}'))
        ticked = not ticked
        assert view.check("a02").is_checked() is ticked, target
        assert view.said() == ("6 chosen" if ticked else "5 chosen") and top_path(page) == "agents", target
    press(level.locator('[data-entry-id="a02"] .ui-row-title'))
    assert not view.check("a02").is_checked() and view.said() == "5 chosen"

    # Far down the list Save and Cancel are whole and take their presses; the list kept its order under every press.
    level.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    page.evaluate(SETTLED)
    press(level.locator('[data-entry-id="b14"] .ui-row-title'))
    assert view.check("b14").is_checked() and view.said() == "6 chosen" and view.ids() == reviewers + others
    bar = level.evaluate(BAR)
    assert bar["scrolled"] and bar["clear"] and bar["inside"] and bar["pressed"] == [True, True], bar
    assert abs(bar["top"] - bar["edge"]) <= 1, f"the bar pins on the edge it must clear, no row showing between: {bar}"
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("choice-end"))
    # A check that focus reaches under the bar comes out from under it, just past the bar's real edge; the keyboard's
    # Shift+Tab does the same (Chromium: WebKit's Tab may pass over a check by the system's setting); focus on the bar
    # moves nothing.
    def under_the_bar(agent_id):
        level.evaluate("""(el, id) => { el.scrollTop += el.querySelector(`[data-entry-id="${id}"] input`).getBoundingClientRect().top
            - el.querySelector('.agents-choice').getBoundingClientRect().top - 4; }""", agent_id)
        page.evaluate(SETTLED)
        top, bottom, _head = level.evaluate(UNDER, agent_id)
        assert top < bottom, "the check is under the bar before focus reaches it"

    def clear_of_the_bar(agent_id, whole=False):
        page.evaluate(SETTLED)
        top, bottom, head = level.evaluate(UNDER, agent_id)
        assert bottom - 1 <= top <= bottom + 72, f"{agent_id}: check at {top}, bar ends at {bottom}"
        assert not whole or bottom - 1 <= head <= bottom + 24, f"{agent_id}: its head at {head}, bar ends at {bottom}"

    under_the_bar("b03")
    view.check("b03").evaluate("node => node.focus()")
    clear_of_the_bar("b03")
    if engine == "chromium":
        under_the_bar("b05")
        view.check("b06").evaluate("node => node.focus({ preventScroll: true })")
        page.keyboard.press("Shift+Tab")
        assert page.evaluate("document.activeElement.closest('[data-entry-id]').dataset.entryId") == "b05"
        clear_of_the_bar("b05", whole=True)
    setup_browser.capture(page, name.format("choice-focus"))
    before = level.evaluate("el => el.scrollTop")
    view.control("save").evaluate("node => node.focus()")
    page.evaluate(SETTLED)
    assert level.evaluate("el => el.scrollTop") == before
    assert server.posts == [], "nothing is written until Save"

    # Meanwhile another window makes a04 a reviewer and rewrites a06: Save writes the two changed marks over that list.
    server.agent("a04")["review_eligible"] = True
    server.agent("a06")["recommended_use"] = "Rewritten in another window."
    server.version += 1
    expected = []
    for row in copy.deepcopy(server.roster["items"]):
        if row["subagent_id"] == "a02":
            del row["review_eligible"]
        elif row["subagent_id"] == "b14":
            row["review_eligible"] = True
        expected.append(row)
    level.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    page.evaluate(SETTLED)
    press(view.control("save"))
    view.saved()
    assert [post["settings"][KEY] for post in server.posts] == [{"enabled": True, "items": expected}]
    assert server.posts[0]["if_unchanged"] == {KEY: "roster@1"} and "allow_empty_review_pool" not in server.posts[0]
    assert not any(path == "/api/settings" for path, _body in ui["posts"]), "no roster write takes the generic save"
    stored = ["a01", "a03", "a04", "a05", "a06", "a10", "b14"]
    assert view.ids() == stored and view.said() == "6 of 7 enabled for review · 1 is Off, so reviews skip it"
    # The long list is gone; what it came to and the way back in are in view, under nothing.
    assert view.control("edit").evaluate("""node => { const at = node.getBoundingClientRect();
        return at.top >= 0 && at.bottom <= innerHeight && node.contains(document.elementFromPoint(at.left + at.width / 2, at.top + at.height / 2)); }""")
    _no_sideways_scroll(page, "agents")
    setup_browser.capture(page, name.format("saved"))

    # In the same visit the one taken out is still on top; Cancel writes nothing, and the keyboard goes the same way.
    press(view.control("edit"))
    assert view.ids()[:8] == ["a01", "a02", "a03", "a04", "a05", "a06", "a10", "b14"] and not view.check("a02").is_checked()
    press(view.check("a02"))
    press(view.control("cancel"))
    assert view.ids() == stored and len(server.posts) == 1
    view.control("edit").focus()
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.dataset.subagentField") == "reviewers-cancel"
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.dataset.subagentField") == "reviewers-edit"
    assert view.ids() == stored and len(server.posts) == 1
    assert not ui["errors"].unexpected(), ui["errors"].report()


def test_reviewer_origin_between_the_bar_and_the_rows_comes_out_from_under_the_bar_for_the_keyboard(request, monkeypatch):
    """While a migration's receipt stands, Reviewer origin's summary sits between the bar and the rows: Shift+Tab from the
    first check, with the bar pinned far down a long list, brings it out from under the bar like a check."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    ui = request.getfixturevalue("subscription_ui")
    ui["backend"]["review_pool"] = {"pool": [], "excluded": [], "last_executions": {}, "row_costs": {}, "config_error": "",
                                    "migration": {"outcome": "factory", "source": "document", "snapshot": "state/review_migrations/1.json"}}
    page, server, level = _agents(ui, POOL, viewport={"width": 1100, "height": 750})
    view = Reviewers(level)
    level.locator('[data-agents-filter="reviewers"]').click()
    view.control("edit").click()
    summary = level.locator("[data-review-pool-history] > summary")
    summary.wait_for(state="visible")
    level.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    page.evaluate(SETTLED)
    assert level.evaluate(BAR)["scrolled"], "the bar is pinned far down the list"
    view.check(view.ids()[0]).evaluate("node => node.focus({ preventScroll: true })")
    page.keyboard.press("Shift+Tab")
    page.evaluate(SETTLED)
    assert page.evaluate("document.activeElement.matches('[data-review-pool-history] > summary')")
    top, bottom = level.evaluate("""level => [level.querySelector('[data-review-pool-history] > summary').getBoundingClientRect().top,
        level.querySelector('.agents-choice').getBoundingClientRect().bottom]""")
    assert bottom - 1 <= top <= bottom + 24, f"the summary at {top}, the bar ends at {bottom}"
    assert server.posts == [] and not ui["errors"].unexpected(), ui["errors"].report()


def test_refused_first_reviewer_save_keeps_subscription_offer_for_retry(subscription_ui, monkeypatch):
    ui = subscription_ui
    page = ui["page"]
    row = _session("subscription", "codex=gpt-test", "Independent review by subscription.", access="readonly")
    server = RosterServer(ui, [], saved=False)  # GET returns no API/local agents
    server.serve(page)
    page.route("**/api/onboarding/subagents/preview", lambda route: route.fulfill(
        json={"available_subagents": {"enabled": True, "items": [row]}}))
    write = server.write

    def decline_first(body):
        if server.posts:
            return write(body)
        server.posts.append(copy.deepcopy(body))
        return 503, {"saved": False, "error": "The settings store is busy."}

    monkeypatch.setattr(server, "write", decline_first)
    page.goto(ui["url"] + "/#settings")
    level = open_settings(page, "agents")
    level.locator('[data-agents-filter="reviewers"]').click()  # awaits the synthetic preview's row
    view = Reviewers(level)
    view.control("edit").click()
    view.check("subscription").check()
    view.control("save").click()
    page.wait_for_function("""() => document.querySelector('#page-settings [data-entry-result]')
        ?.textContent.includes('The settings store is busy.')""")
    assert view.ids() == ["subscription"] and view.check("subscription").is_checked()
    assert view.control("save").is_enabled() and view.control("cancel").is_enabled()
    assert not server.saved and len(server.posts) == 1
    setup_browser.capture(page, "agents-reviewers-first-save-refused")
    view.control("save").click()
    view.saved()
    assert len(server.posts) == 2 and server.posts[0] == server.posts[1]
    assert server.saved and server.roster["items"] == [{**row, "review_eligible": True}]
    assert view.ids() == ["subscription"] and view.said() == "1 of 1 enabled for review"
    assert not ui["errors"].unexpected(), ui["errors"].report()


def test_leaving_no_reviewer_on_asks_for_that_save_and_permissions_leads_to_the_first_one(subscription_ui):
    ui = subscription_ui
    items = [SCENE[0], SCENE[1], {**SCENE[2], "review_eligible": True, "enabled": False}]
    page, server, level = _agents(ui, items, viewport={"width": 1100, "height": 750})
    view = Reviewers(level)
    dialog = page.locator(".confirm-dialog")
    level.locator('[data-agents-filter="reviewers"]').click()
    view.control("edit").click()
    level.locator('[data-entry-id="reviewer"]').click()
    assert view.said() == "1 chosen, none on: the main model will review alone"

    # No: the refused body alone was sent, and the choice stands as it was made.
    view.control("save").click()
    dialog.wait_for(state="visible")
    assert ASKS in dialog.inner_text()
    setup_browser.capture(page, "agents-reviewers-asks-1100x750")
    dialog.locator("[data-confirm-cancel]").click()
    page.wait_for_function("""() => { const save = document.querySelector('#page-settings [data-subagent-field="reviewers-save"]');
        return save && !save.disabled && !document.querySelector('.confirm-dialog'); }""")
    assert len(server.posts) == 1 and server.roster["items"] == items
    assert not view.check("reviewer").is_checked() and view.check("scout").is_checked() and not view.check("recheck").is_checked()
    # Yes: the same body again with the flag; nobody's availability moved.
    view.control("save").click()
    dialog.wait_for(state="visible")
    dialog.locator("[data-confirm-ok]").click()
    view.saved()
    assert server.posts[1] == server.posts[0] and server.posts[2] == {**server.posts[1], "allow_empty_review_pool": True}
    unmarked = {key: value for key, value in items[0].items() if key != "review_eligible"}
    assert server.roster["items"] == [unmarked, items[1], items[2]] and len(server.posts) == 3
    alone = "so the main model reviews alone: one model, no second opinion"
    assert view.said() == f"0 of 1 enabled for review · 1 is Off, {alone}"
    # Said once, as the warning it is: the line under the rows that says it in the other views stays out of this one.
    assert level.locator("[data-reviewers-said]").get_attribute("data-tone") == "warn"
    assert level.locator("[data-review-pool-empty]").is_hidden()

    # Nobody marked at all: the filter stays, and Permissions still leads to choosing the first one.
    view.control("edit").click()
    level.locator('[data-entry-id="scout"]').click()
    view.control("save").click()
    dialog.wait_for(state="visible")
    dialog.locator("[data-confirm-ok]").click()
    view.saved()
    assert view.said() == f"No agent reviews now, {alone}" and level.locator("[data-entry-id]").count() == 0
    setup_browser.capture(page, "agents-reviewers-alone-1100x750")
    open_settings(page, "permissions").locator('[data-setting-row="permissions:reviewers"]').click()
    level = settings_page(page, "agents")
    level.locator("[data-reviewers]").wait_for(state="visible")
    view = Reviewers(level)
    assert level.locator('[data-agents-filter="reviewers"]').get_attribute("aria-pressed") == "true"
    view.control("edit").click()
    level.locator('[data-entry-id="recheck"]').click()
    view.control("save").click()
    view.saved()
    assert view.said() == "1 of 1 enabled for review" and dialog.count() == 0
    assert server.agent("recheck") == {**items[1], "review_eligible": True}
    assert not ui["errors"].unexpected(), ui["errors"].report()
